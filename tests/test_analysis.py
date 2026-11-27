"""Tests for the saliency checks, stain distance and the app's input handling.

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

import numpy as np
import torch
from PIL import Image

from hospitalshift.analysis import saliency
from hospitalshift.analysis.errors import stain_distance
from hospitalshift.models import build_model
from hospitalshift.serving.predictor import prepare_patch


def test_centre_mass_of_a_uniform_map_is_one_ninth():
    assert torch.allclose(saliency.centre_mass(torch.ones(3, 96, 96)), torch.full((3,), 1 / 9))


def test_centre_mass_is_one_when_all_saliency_is_central():
    cam = torch.zeros(2, 96, 96)
    cam[:, 40:56, 40:56] = 1.0
    assert torch.allclose(saliency.centre_mass(cam), torch.ones(2))


def test_occlusion_changes_only_the_requested_block():
    x = torch.rand(2, 3, 96, 96)
    out = saliency.occlude(x, 32, 32)
    changed = (out != x).any(dim=1)
    assert changed[:, 32:64, 32:64].all()
    changed[:, 32:64, 32:64] = False
    assert not changed.any()
    assert len(saliency.OFF_CENTRE_BLOCKS) == 8 and (32, 32) not in saliency.OFF_CENTRE_BLOCKS


def test_grad_cam_returns_one_normalised_map_per_image():
    model = build_model("resnet50", pretrained=False).eval()
    cam = saliency.grad_cam(model, torch.rand(2, 3, 96, 96))
    assert cam.shape == (2, 96, 96)
    assert cam.min() >= 0 and cam.max() <= 1 + 1e-6


class _CentreOnlyModel(torch.nn.Module):
    """Toy classifier whose tumor margin is the sum of the centre block's red channel."""

    def forward(self, x):
        margin = x[:, 0, 32:64, 32:64].sum(dim=(1, 2))
        return torch.stack([torch.zeros_like(margin), margin], dim=1)


def test_occlusion_map_finds_the_only_block_the_model_reads():
    images = torch.zeros(2, 3, 96, 96)
    images[:, :, 32:64, 32:64] = 1.0
    drops = saliency.occlusion_map(_CentreOnlyModel(), images)
    assert drops.shape == (2, 3, 3)
    # Hiding the centre replaces it with the image mean (1/9): the margin falls by 1024 * 8/9.
    assert torch.allclose(drops[:, 1, 1], torch.full((2,), 1024 * 8 / 9))
    off = drops.clone()
    off[:, 1, 1] = 0
    assert torch.allclose(off, torch.zeros_like(off))
    centre, off_centre = saliency.occlusion_drops(_CentreOnlyModel(), images)
    assert torch.allclose(centre, drops[:, 1, 1]) and torch.allclose(off_centre, torch.zeros(2))


def test_ensemble_averages_member_probabilities(tmp_path, monkeypatch):
    from hospitalshift.analysis import ensemble, errors

    monkeypatch.setattr(errors, "RUNS_DIR", tmp_path)
    rows, labels = np.arange(4), np.array([0, 1, 1, 0])
    for run_id, p in (("a", [0.1, 0.9, 0.4, 0.2]), ("b", [0.3, 0.7, 0.8, 0.6])):
        (tmp_path / run_id).mkdir()
        p = np.array(p)
        np.savez(tmp_path / run_id / "preds_val.npz", logits=np.log(np.stack([1 - p, p], 1)), labels=labels, rows=rows)
    logits, _, _ = ensemble.average_logits(["a", "b"], "val")
    prob = np.exp(logits)[:, 1]
    assert np.allclose(prob, [0.2, 0.8, 0.6, 0.4], atol=1e-5)
    # Averaging fixes patch 2 (0.4 -> 0.6) and patch 3 stays correct: all four right.
    assert ensemble.ensemble_metrics(["a", "b"], "val", np.zeros(4))["accuracy"] == 1.0


def _tissue_like(n=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (0.35 + 0.5 * torch.rand(n, 3, 96, 96, generator=g)).clamp(0, 1)


def test_stain_transfer_to_the_same_profile_is_the_identity():
    from hospitalshift.analysis import counterfactual as cf

    x = _tissue_like()
    mean, std = torch.tensor([0.05, 0.03]), torch.tensor([0.02, 0.01])
    out = cf.transfer_stain(x, mean.expand(3, 2), std.expand(3, 2), mean, std)
    assert torch.allclose(out, x, atol=1e-4)


def test_stain_transfer_moves_tissue_statistics_towards_the_target():
    from hospitalshift.analysis import counterfactual as cf

    x = _tissue_like()
    mean, std = cf.tissue_moments(x)
    target = mean.mean(dim=0) + torch.tensor([0.05, 0.0])
    out = cf.transfer_stain(x, mean, std, target, std.mean(dim=0))
    new_mean, _ = cf.tissue_moments(out)
    assert (new_mean[:, 0] > mean[:, 0] + 0.02).all()  # more haematoxylin, as asked


def test_unit_stain_scaling_and_greyscale():
    from hospitalshift.analysis import counterfactual as cf

    x = _tissue_like()
    assert torch.allclose(cf.scale_stain(x, "eosin", 1.0), x, atol=1e-4)
    grey = cf.greyscale(x)
    assert grey.shape == x.shape and torch.equal(grey[:, 0], grey[:, 1]) and torch.equal(grey[:, 1], grey[:, 2])


def test_overlay_keeps_image_shape_and_type():
    image = (np.random.default_rng(0).random((96, 96, 3)) * 255).astype(np.uint8)
    blended = saliency.overlay(image, np.random.default_rng(1).random((96, 96)))
    assert blended.shape == (96, 96, 3) and blended.dtype == np.uint8


def test_stain_distance_is_larger_for_points_far_from_the_reference():
    rng = np.random.default_rng(0)
    reference = rng.normal(0, 1, size=(5000, 3))
    near, far = np.zeros((1, 3)), np.full((1, 3), 5.0)
    assert stain_distance(far, reference)[0] > 5 * stain_distance(near, reference)[0] + 1


def test_uploaded_images_of_any_size_become_96px_rgb_patches():
    wide = Image.fromarray((np.random.default_rng(0).random((200, 320, 4)) * 255).astype(np.uint8), mode="RGBA")
    patch = prepare_patch(wide)
    assert patch.shape == (96, 96, 3) and patch.dtype == np.uint8
    exact = (np.random.default_rng(1).random((96, 96, 3)) * 255).astype(np.uint8)
    assert np.array_equal(prepare_patch(exact), exact)
