"""Colour deconvolution for H&E-stained tissue, on batched GPU tensors.

Histology slides are stained with haematoxylin (blue-purple, nuclei) and eosin
(pink, cytoplasm). Hospitals differ in stain batches and scanners, which shifts
the colour of otherwise similar tissue. Following Ruifrok & Johnston (2001) and
the HED augmentation of Tellez et al. (2019), an RGB image is converted to
optical density and unmixed into Haematoxylin, Eosin and DAB (residual)
channels, where stain concentration can be perturbed directly.

The conversion matrices are those of scikit-image's `rgb2hed`. Unlike
scikit-image, negative stain values are not clipped, so converting to HED and
back reproduces the input exactly.

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import math

import torch

# Rows are the RGB optical-density signatures of haematoxylin, eosin and DAB.
RGB_FROM_HED = torch.tensor(
    [
        [0.65, 0.70, 0.29],
        [0.07, 0.99, 0.11],
        [0.27, 0.57, 0.78],
    ],
    dtype=torch.float64,
)
HED_FROM_RGB = torch.linalg.inv(RGB_FROM_HED)

_EPS = 1e-6
_LOG_EPS = math.log(_EPS)


def rgb_to_hed(rgb: torch.Tensor) -> torch.Tensor:
    """Unmix RGB images [B, 3, H, W] in [0, 1] into stain channels [B, 3, H, W]."""
    matrix = HED_FROM_RGB.to(rgb.device, torch.float32)
    density = torch.log(rgb.float().clamp_min(_EPS)) / _LOG_EPS
    return torch.einsum("bchw,cs->bshw", density, matrix).contiguous()


def hed_to_rgb(hed: torch.Tensor) -> torch.Tensor:
    """Recombine stain channels [B, 3, H, W] into RGB images in [0, 1]."""
    matrix = RGB_FROM_HED.to(hed.device, torch.float32)
    density = torch.einsum("bshw,sc->bchw", hed.float(), matrix)
    # einsum may return a permuted view; hand back an ordinary NCHW tensor.
    return torch.exp(density * _LOG_EPS).clamp(0.0, 1.0).contiguous()


def tissue_weight(rgb: torch.Tensor, zero_below: float = 0.004, full_at: float = 0.03) -> torch.Tensor:
    """Soft mask [B, 1, H, W]: 0 on unstained glass, rising to 1 on stained tissue.

    It is the mean normalised optical density of a pixel, mapped linearly so
    that `zero_below` (near-white glass, about RGB 0.95) gives 0 and `full_at`
    (a lightly stained pixel) or anything darker gives 1.
    """
    density = torch.log(rgb.float().clamp_min(_EPS)) / _LOG_EPS
    weight = (density.mean(dim=1, keepdim=True) - zero_below) / (full_at - zero_below)
    return weight.clamp(0.0, 1.0)


def scale_shift_stains(rgb: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """Apply stain' = alpha * stain + beta * tissue_weight per image and stain channel.

    `alpha` and `beta` have shape [B, 3] (haematoxylin, eosin, residual). With
    alpha = 1 and beta = 0 the image is returned unchanged.

    The additive shift is weighted by how much stain a pixel already holds.
    Stain binds to tissue, so a hospital that stains more heavily does not turn
    blank glass pink; without the weighting the background would be tinted.
    """
    hed = rgb_to_hed(rgb)
    shift = beta[:, :, None, None] * tissue_weight(rgb)
    return hed_to_rgb(hed * alpha[:, :, None, None] + shift)


def stain_statistics(rgb: torch.Tensor) -> torch.Tensor:
    """Per-image mean and standard deviation of the H and E channels: [B, 4]."""
    hed = rgb_to_hed(rgb)[:, :2]
    return torch.cat([hed.mean(dim=(2, 3)), hed.std(dim=(2, 3))], dim=1)
