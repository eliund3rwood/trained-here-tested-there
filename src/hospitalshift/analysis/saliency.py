"""Grad-CAM saliency for the CNN classifiers, with two quantitative sanity checks.

Grad-CAM (Selvaraju et al., ICCV 2017) weights the last convolutional feature
maps by the gradient of a class score and sums them, giving a coarse map of the
image regions that most increase that score.

A saliency map is evidence about what a model is sensitive to, not proof that
it localises tumor correctly. Camelyon17 offers one checkable fact: a patch is
labelled tumor when its central 32x32 region contains tumor. Two checks use it:

    centre mass       the share of saliency inside the central region
                      (a uniform map scores 1/9)
    centre occlusion  how much the tumor probability falls when the centre is
                      hidden, compared with hiding an off-centre block

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..models import PatchClassifier

CENTRE = slice(32, 64)
# The eight 32x32 blocks surrounding the centre block of a 96x96 patch.
OFF_CENTRE_BLOCKS = [(r, c) for r in (0, 32, 64) for c in (0, 32, 64) if (r, c) != (32, 32)]


def grad_cam(model: PatchClassifier, images: torch.Tensor) -> torch.Tensor:
    """Grad-CAM for the tumor-versus-normal margin.

    `images` is a float batch [B, 3, 96, 96] in [0, 1]. Returns maps
    [B, 96, 96] scaled so each map's maximum is 1.
    """
    if model.spec.family != "cnn":
        raise ValueError("Grad-CAM is implemented for the CNN models only")
    model.eval()
    with torch.enable_grad():
        features = model.backbone.forward_features(model.preprocess(images))
        logits = model.backbone.forward_head(features)
        margin = (logits[:, 1] - logits[:, 0]).sum()
        gradients = torch.autograd.grad(margin, features)[0]
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * features).sum(dim=1, keepdim=True)).float()
    cam = F.interpolate(cam, size=images.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    return (cam / cam.amax(dim=(1, 2), keepdim=True).clamp_min(1e-8)).detach()


def centre_mass(cam: torch.Tensor) -> torch.Tensor:
    """Fraction of each map's total saliency that lies in the central 32x32 region."""
    total = cam.sum(dim=(1, 2)).clamp_min(1e-8)
    return cam[:, CENTRE, CENTRE].sum(dim=(1, 2)) / total


def occlude(images: torch.Tensor, top: int, left: int, size: int = 32) -> torch.Tensor:
    """Replace one square block of every image with that image's mean colour."""
    out = images.clone()
    fill = images.mean(dim=(2, 3), keepdim=True)
    out[:, :, top : top + size, left : left + size] = fill
    return out


@torch.no_grad()
def tumor_probability(model: PatchClassifier, images: torch.Tensor) -> torch.Tensor:
    model.eval()
    with torch.autocast(images.device.type, dtype=torch.float16, enabled=images.device.type == "cuda"):
        logits = model(images)
    return logits.float().softmax(dim=1)[:, 1]


@torch.no_grad()
def occlusion_drops(model: PatchClassifier, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fall in tumor probability when the centre is hidden, and the mean fall for off-centre blocks."""
    base = tumor_probability(model, images)
    centre_drop = base - tumor_probability(model, occlude(images, 32, 32))
    off_drops = torch.stack(
        [base - tumor_probability(model, occlude(images, r, c)) for r, c in OFF_CENTRE_BLOCKS]
    )
    return centre_drop, off_drops.mean(dim=0)


def overlay(image: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a saliency map over an RGB uint8 image; returns uint8 [H, W, 3]."""
    import matplotlib

    heat = matplotlib.colormaps["inferno"](cam)[..., :3]
    weight = (alpha * cam)[..., None]
    blended = (1 - weight) * (image.astype(np.float32) / 255.0) + weight * heat
    return (np.clip(blended, 0, 1) * 255).astype(np.uint8)
