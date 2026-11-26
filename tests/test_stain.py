"""Tests for HED colour deconvolution.

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

import numpy as np
import torch
from skimage.color import rgb2hed

from hospitalshift.stain import hed_to_rgb, rgb_to_hed, scale_shift_stains, stain_statistics


def _random_rgb(batch=4, size=16, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(batch, 3, size, size, generator=generator) * 0.95 + 0.03


def test_round_trip_reproduces_the_image():
    rgb = _random_rgb()
    assert torch.allclose(hed_to_rgb(rgb_to_hed(rgb)), rgb, atol=1e-4)


def test_matches_scikit_image_where_it_does_not_clip():
    rgb = _random_rgb(batch=2)
    ours = rgb_to_hed(rgb).clamp_min(0).permute(0, 2, 3, 1).numpy()
    reference = np.stack([rgb2hed(image.permute(1, 2, 0).numpy()) for image in rgb])
    assert np.allclose(ours, reference, atol=1e-4)


def test_identity_parameters_leave_the_image_unchanged():
    rgb = _random_rgb()
    out = scale_shift_stains(rgb, torch.ones(4, 3), torch.zeros(4, 3))
    assert torch.allclose(out, rgb, atol=1e-4)


def test_more_haematoxylin_darkens_the_image():
    rgb = _random_rgb()
    alpha = torch.ones(4, 3)
    beta = torch.zeros(4, 3)
    beta[:, 0] = 0.05
    assert scale_shift_stains(rgb, alpha, beta).mean() < rgb.mean()


def test_additive_shift_leaves_blank_glass_white():
    glass = torch.full((2, 3, 16, 16), 0.97)
    beta = torch.full((2, 3), 0.015)
    shifted = scale_shift_stains(glass, torch.ones(2, 3), beta)
    assert (glass - shifted).abs().max() < 0.03
    tissue = torch.tensor([0.6, 0.3, 0.6]).view(1, 3, 1, 1).expand(2, 3, 16, 16)
    assert (tissue - scale_shift_stains(tissue, torch.ones(2, 3), beta)).abs().max() > 0.05


def test_stain_statistics_shape():
    assert stain_statistics(_random_rgb(batch=5)).shape == (5, 4)
