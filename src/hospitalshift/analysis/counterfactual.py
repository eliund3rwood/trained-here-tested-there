"""Counterfactual stain interventions: change only the colour, measure the prediction.

Each intervention edits stain appearance and nothing else: the tissue, the
patch geometry and the label are unchanged, so any change in a model's answer
is caused by the colour edit.

    stain sweep      scale haematoxylin or eosin concentration by a factor
    stain transfer   recolour patches so their stain statistics match those of
                     a given hospital (matching each stain channel's mean and
                     spread over tissue pixels, in HED space)
    greyscale        remove colour entirely

Recolouring a patch as its own hospital is the identity, which serves as the
control; recolouring it as another training hospital gives a stain profile the
models saw in training, but on tissue they never saw in that colouring.

These interventions show how sensitive predictions are to stain appearance.
They do not show that staining is the only difference between hospitals;
scanners, tissue preparation and patient populations also differ.

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import numpy as np
import torch

from ..data import Camelyon17
from ..stain import hed_to_rgb, rgb_to_hed, scale_shift_stains, tissue_weight

STAINS = {"haematoxylin": 0, "eosin": 1}
# Where each hospital's patches are read from when measuring its stain profile.
# Training-hospital profiles use training patches, never the evaluation patches.
HOSPITAL_SPLITS = {0: "train", 3: "train", 4: "train", 1: "val", 2: "test"}


def to_tensor(images: np.ndarray, device: torch.device) -> torch.Tensor:
    """uint8 [B, 96, 96, 3] -> float [B, 3, 96, 96] in [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(images)).to(device).permute(0, 3, 1, 2).float().div_(255.0)


def tissue_moments(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Tissue-weighted mean and standard deviation of the H and E channels per image: two [B, 2]."""
    hed = rgb_to_hed(rgb)[:, :2]
    w = tissue_weight(rgb)
    total = w.sum(dim=(2, 3)).clamp_min(1e-6)
    mean = (w * hed).sum(dim=(2, 3)) / total
    var = (w * (hed - mean[:, :, None, None]) ** 2).sum(dim=(2, 3)) / total
    return mean, var.clamp_min(1e-12).sqrt()


@torch.no_grad()
def hospital_profiles(dataset: Camelyon17, device: torch.device, n: int = 3000, seed: int = 0) -> dict[int, dict]:
    """Average tissue stain mean and spread for each hospital, from a fixed sample of its patches."""
    centers = dataset.meta["center"].to_numpy()
    rng = np.random.default_rng(seed)
    profiles = {}
    for hospital, split in HOSPITAL_SPLITS.items():
        rows = dataset.rows(split)
        rows = rows[centers[rows] == hospital]
        rows = np.sort(rng.choice(rows, size=min(n, len(rows)), replace=False))
        means, stds = [], []
        for start in range(0, len(rows), 1000):
            m, s = tissue_moments(to_tensor(dataset.load(split, rows=rows[start : start + 1000]).images, device))
            means.append(m)
            stds.append(s)
        profiles[hospital] = {"mean": torch.cat(means).mean(dim=0), "std": torch.cat(stds).mean(dim=0)}
    return profiles


def transfer_stain(
    rgb: torch.Tensor,
    source_mean: torch.Tensor,
    source_std: torch.Tensor,
    target_mean: torch.Tensor,
    target_std: torch.Tensor,
) -> torch.Tensor:
    """Recolour images from their own hospital's stain profile to a target hospital's.

    `source_*` are [B, 2] (the profile of each image's hospital) and `target_*`
    are [2]. The map is hospital to hospital, h' = target_mean + (h - source_mean)
    * target_std / source_std, so differences between patches of one hospital
    (tumor patches hold more haematoxylin) are kept rather than equalised. The
    change is blended in by the tissue mask, so blank glass stays blank, and the
    residual (third) channel is left unchanged.
    """
    hed = rgb_to_hed(rgb)
    h_e = hed[:, :2]
    scale = (target_std[None, :] / source_std)[:, :, None, None]
    moved = target_mean[None, :, None, None] + (h_e - source_mean[:, :, None, None]) * scale
    w = tissue_weight(rgb)
    out = hed.clone()
    out[:, :2] = h_e + w * (moved - h_e)
    return hed_to_rgb(out)


def scale_stain(rgb: torch.Tensor, stain: str, factor: float) -> torch.Tensor:
    """Multiply one stain's concentration by `factor` (1 leaves the image unchanged)."""
    alpha = torch.ones(len(rgb), 3, device=rgb.device)
    alpha[:, STAINS[stain]] = factor
    return scale_shift_stains(rgb, alpha, torch.zeros_like(alpha))


def greyscale(rgb: torch.Tensor) -> torch.Tensor:
    """Luminance replicated over three channels (ITU-R BT.601 weights)."""
    weights = torch.tensor([0.299, 0.587, 0.114], device=rgb.device)[None, :, None, None]
    return (rgb * weights).sum(dim=1, keepdim=True).expand(-1, 3, -1, -1).contiguous()
