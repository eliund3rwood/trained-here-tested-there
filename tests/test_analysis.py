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
