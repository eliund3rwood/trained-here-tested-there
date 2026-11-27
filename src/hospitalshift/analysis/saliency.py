"""Grad-CAM saliency for the CNN classifiers, with two quantitative sanity checks.

Grad-CAM (Selvaraju et al., ICCV 2017) weights the last convolutional feature
maps by the gradient of a class score and sums them, giving a coarse map of the
image regions that most increase that score.

A saliency map is evidence about what a model is sensitive to, not proof that
it localises tumor correctly. Camelyon17 offers one checkable fact: a patch is
labelled tumor when its central 32x32 region contains tumor. Two checks use it:

    centre mass       the share of saliency inside the central region
                      (a uniform map scores 1/9)
    centre occlusion  how much the tumor margin (log-odds) falls when the
                      centre is hidden, compared with hiding an off-centre block

Grad-CAM here works from a 7x7 feature map, and it shows structure even for a
blank grey image (border padding shapes the last feature maps), so the direct
occlusion test is the more trustworthy of the two. The analysis reports both,
with the grey-image control.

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
    # Only the gradient with respect to the last feature maps is needed, so the
    # backbone runs without autograd and only the head is differentiated. This
    # keeps memory near that of plain inference.
    with torch.no_grad():
        features = model.backbone.forward_features(model.preprocess(images))
    features.requires_grad_(True)
    with torch.enable_grad():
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
def _logits(model: PatchClassifier, images: torch.Tensor) -> torch.Tensor:
    model.eval()
    with torch.autocast(images.device.type, dtype=torch.float16, enabled=images.device.type == "cuda"):
        return model(images).float()


def tumor_probability(model: PatchClassifier, images: torch.Tensor) -> torch.Tensor:
    return _logits(model, images).softmax(dim=1)[:, 1]


def tumor_margin(model: PatchClassifier, images: torch.Tensor) -> torch.Tensor:
    """Tumor logit minus normal logit (the log-odds of tumor)."""
    logits = _logits(model, images)
    return logits[:, 1] - logits[:, 0]


def occlusion_map(model: PatchClassifier, images: torch.Tensor) -> torch.Tensor:
    """Fall in the tumor margin when each 32x32 block is hidden: [B, 3, 3].

    Measured on the margin rather than the probability, because a confident
    model's probability sits at 0.99 and barely moves even when its evidence
    is removed. Works for any model, CNN or ViT.
    """
    base = tumor_margin(model, images)
    drops = torch.empty(len(images), 3, 3, device=images.device)
    for r in range(3):
        for c in range(3):
            drops[:, r, c] = base - tumor_margin(model, occlude(images, 32 * r, 32 * c))
    return drops


def occlusion_drops(model: PatchClassifier, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Margin fall when the centre is hidden, and the mean fall over the eight off-centre blocks."""
    drops = occlusion_map(model, images)
    off_centre = torch.stack([drops[:, r // 32, c // 32] for r, c in OFF_CENTRE_BLOCKS])
    return drops[:, 1, 1], off_centre.mean(dim=0)


def block_map(drops: np.ndarray) -> np.ndarray:
    """A 3x3 occlusion map (margin drops) scaled to [0, 1] and expanded to 96x96 pixels for display.

    Blocks whose removal raises the tumor score are shown as zero.
    """
    scaled = np.clip(drops, 0, None)
    scaled = scaled / max(float(scaled.max()), 1e-8)
    return np.kron(scaled, np.ones((32, 32)))


def overlay(image: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a saliency map over an RGB uint8 image; returns uint8 [H, W, 3]."""
    import matplotlib

    heat = matplotlib.colormaps["inferno"](cam)[..., :3]
    weight = (alpha * cam)[..., None]
    blended = (1 - weight) * (image.astype(np.float32) / 255.0) + weight * heat
    return (np.clip(blended, 0, 1) * 255).astype(np.uint8)
