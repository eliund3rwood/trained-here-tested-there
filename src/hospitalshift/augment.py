"""Batched GPU augmentation for histology patches.

A Camelyon17 label states whether the central 32x32 region of the 96x96 patch
contains tumor. Spatial augmentation is therefore restricted to the eight
symmetries of the square (flips and 90-degree rotations), which map the central
region onto itself. Cropping, translation and scaling are deliberately absent:
they could move tumor into or out of the labelled region and silently corrupt
the label.

Augmentation levels, each including the previous spatial transforms:
    none        no augmentation
    geom        random flips and 90-degree rotations
    geom_color  geom + brightness, contrast, saturation and hue jitter
    geom_hed    geom + stain jitter in HED space (Tellez et al., 2019)

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .stain import scale_shift_stains

LEVELS = ("none", "geom", "geom_color", "geom_hed")

_GRAY = torch.tensor([0.299, 0.587, 0.114])


@dataclass
class AugmentConfig:
    level: str = "none"
    # Colour jitter half-ranges.
    brightness: float = 0.25
    contrast: float = 0.25
    saturation: float = 0.25
    hue: float = 0.04
    # Stain jitter: alpha ~ U(1 - s, 1 + s), beta ~ U(-b, b) per stain channel.
    # Defaults span roughly the slide-to-slide stain variation measured inside the
    # training hospitals (see docs/design_decisions.md).
    hed_scale: float = 0.4
    hed_shift: float = 0.015


def _uniform(n: int, low: float, high: float, device, generator) -> torch.Tensor:
    return torch.rand(n, device=device, generator=generator) * (high - low) + low


def random_dihedral(x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Apply an independent random flip and 90-degree rotation to each image."""
    n = x.shape[0]
    flip = torch.rand(n, device=x.device, generator=generator) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    turns = torch.randint(0, 4, (n,), device=x.device, generator=generator)
    out = x.clone()
    for k in (1, 2, 3):
        chosen = turns == k
        if chosen.any():
            out[chosen] = torch.rot90(x[chosen], k, dims=(-2, -1))
    return out


def color_jitter(x: torch.Tensor, cfg: AugmentConfig, generator=None) -> torch.Tensor:
    """Per-image brightness, contrast, saturation and hue jitter on [B, 3, H, W]."""
    n, device = x.shape[0], x.device
    gray_w = _GRAY.to(device, x.dtype)[None, :, None, None]

    b = _uniform(n, 1 - cfg.brightness, 1 + cfg.brightness, device, generator)
    x = x * b[:, None, None, None]

    c = _uniform(n, 1 - cfg.contrast, 1 + cfg.contrast, device, generator)
    mean = (x * gray_w).sum(1, keepdim=True).mean(dim=(2, 3), keepdim=True)
    x = (x - mean) * c[:, None, None, None] + mean

    s = _uniform(n, 1 - cfg.saturation, 1 + cfg.saturation, device, generator)
    gray = (x * gray_w).sum(1, keepdim=True)
    x = (x - gray) * s[:, None, None, None] + gray

    # Hue: rotate the chroma plane of YIQ space by a random angle.
    angle = _uniform(n, -cfg.hue, cfg.hue, device, generator) * 2 * math.pi
    cos, sin = torch.cos(angle), torch.sin(angle)
    to_yiq = torch.tensor(
        [[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]],
        device=device,
        dtype=x.dtype,
    )
    from_yiq = torch.linalg.inv(to_yiq)
    rotate = torch.zeros(n, 3, 3, device=device, dtype=x.dtype)
    rotate[:, 0, 0] = 1
    rotate[:, 1, 1], rotate[:, 1, 2] = cos, -sin
    rotate[:, 2, 1], rotate[:, 2, 2] = sin, cos
    transform = from_yiq @ rotate @ to_yiq
    x = torch.einsum("bij,bjhw->bihw", transform, x)
    return x.clamp(0.0, 1.0).contiguous()


def hed_jitter(x: torch.Tensor, cfg: AugmentConfig, generator=None) -> torch.Tensor:
    """Randomly rescale and shift the concentration of each stain, per image."""
    n, device = x.shape[0], x.device
    alpha = torch.rand(n, 3, device=device, generator=generator) * 2 * cfg.hed_scale + (1 - cfg.hed_scale)
    beta = (torch.rand(n, 3, device=device, generator=generator) * 2 - 1) * cfg.hed_shift
    return scale_shift_stains(x, alpha, beta)


class GpuAugment:
    """Callable that augments a float batch [B, 3, H, W] in [0, 1] on its device."""

    def __init__(self, cfg: AugmentConfig, seed: int = 0, device: str | torch.device = "cuda"):
        if cfg.level not in LEVELS:
            raise ValueError(f"Unknown augmentation level {cfg.level!r}; choose from {LEVELS}")
        self.cfg = cfg
        self.generator = torch.Generator(device=device).manual_seed(seed)

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        level = self.cfg.level
        if level == "none":
            return x
        x = random_dihedral(x, self.generator)
        if level == "geom_color":
            x = color_jitter(x, self.cfg, self.generator)
        elif level == "geom_hed":
            x = hed_jitter(x, self.cfg, self.generator)
        return x
