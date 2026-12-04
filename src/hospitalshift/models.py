"""Model factory: pretrained backbones from timm with a two-class head.

Each entry maps a short project name to a timm checkpoint. The input
normalisation constants are read from the checkpoint's own configuration, so a
model is always fed data normalised the way it was pretrained.

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES = 2


@dataclass(frozen=True)
class ModelSpec:
    timm_name: str
    family: str  # "cnn" or "vit"
    description: str


REGISTRY: dict[str, ModelSpec] = {
    "resnet50": ModelSpec("resnet50.a1_in1k", "cnn", "ResNet-50, ImageNet-1k supervised"),
    "densenet121": ModelSpec("densenet121.tv_in1k", "cnn", "DenseNet-121, ImageNet-1k supervised"),
    "vit_small_dino": ModelSpec(
        "vit_small_patch16_224.dino", "vit", "ViT-S/16, ImageNet-1k self-supervised (DINO)"
    ),
    "vit_small_deit": ModelSpec(
        "deit_small_patch16_224.fb_in1k", "vit", "ViT-S/16, ImageNet-1k supervised (DeiT)"
    ),
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PatchClassifier(nn.Module):
    """A timm backbone plus the preprocessing it expects.

    The module takes float RGB images in [0, 1] at any resolution, resizes them
    to `image_size`, normalises them, and returns two-class logits. Keeping the
    preprocessing inside the module means training, evaluation, analysis and
    the web app cannot disagree about it.
    """

    def __init__(self, backbone: nn.Module, spec: ModelSpec, image_size: int, mean, std):
        super().__init__()
        self.backbone = backbone
        self.spec = spec
        self.image_size = image_size
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.image_size:
            x = F.interpolate(x, size=self.image_size, mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        # Force the standard NCHW memory layout. On the development machine
        # (PyTorch 2.15 + cu132, RTX 5070, Windows) convolution training on
        # channels-last tensors was about seven times slower, and some upstream
        # operations (for example einsum in the stain jitter) return tensors in
        # that layout without being asked to. See ATTRIBUTION.md (debugging item 1).
        return x.contiguous(memory_format=torch.contiguous_format)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(self.preprocess(x))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Pooled features that feed the classifier head."""
        features = self.backbone.forward_features(self.preprocess(x))
        return self.backbone.forward_head(features, pre_logits=True)


def build_model(
    name: str,
    pretrained: bool = True,
    image_size: int = 224,
    drop_rate: float = 0.0,
    drop_path_rate: float = 0.0,
) -> PatchClassifier:
    """Create a classifier by project name (see REGISTRY)."""
    if name not in REGISTRY:
        raise ValueError(f"Unknown model {name!r}; choose from {sorted(REGISTRY)}")
    spec = REGISTRY[name]

    kwargs = {"pretrained": pretrained, "num_classes": NUM_CLASSES, "drop_rate": drop_rate}
    if spec.family == "vit":
        kwargs["drop_path_rate"] = drop_path_rate
        kwargs["img_size"] = image_size  # position embeddings are resampled if needed
    backbone = timm.create_model(spec.timm_name, **kwargs)

    cfg = backbone.pretrained_cfg or {}
    mean = cfg.get("mean", IMAGENET_MEAN)
    std = cfg.get("std", IMAGENET_STD)

    return PatchClassifier(backbone, spec, image_size, mean, std)


def freeze_backbone(model: PatchClassifier) -> None:
    """Leave only the classifier head trainable (linear probing)."""
    for parameter in model.backbone.parameters():
        parameter.requires_grad = False
    for parameter in model.backbone.get_classifier().parameters():
        parameter.requires_grad = True


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
