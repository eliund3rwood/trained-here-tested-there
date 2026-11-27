"""Inference for the web app: load the released checkpoints and score one patch.

The predictor holds a small set of models (a naive classifier and the robust
ones), applies an optional stain change to the input patch, and returns each
model's tumor probability with an occlusion map (which 32x32 block, when
hidden, lowers the tumor score most). It runs
on a GPU when one is available and on a CPU otherwise.

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from ..analysis.saliency import block_map, occlusion_map, overlay
from ..data import PATCH_SIZE
from ..models import PatchClassifier, build_model
from ..stain import scale_shift_stains
from ..utils import PROJECT_ROOT

MODELS_DIR = PROJECT_ROOT / "models"
MANIFEST_PATH = MODELS_DIR / "checkpoints.json"
WEIGHTS_DIR = MODELS_DIR / "weights"


@dataclass
class LoadedModel:
    key: str
    label: str
    role: str  # "naive" or "robust"
    model: PatchClassifier


@dataclass
class Prediction:
    key: str
    label: str
    role: str
    prob_tumor: float
    saliency: np.ndarray | None  # uint8 [96, 96, 3] occlusion overlay

    @property
    def decision(self) -> str:
        return "tumor" if self.prob_tumor >= 0.5 else "normal"


def prepare_patch(image: Image.Image | np.ndarray) -> np.ndarray:
    """Convert any input image to an RGB uint8 array of shape [96, 96, 3].

    Images that are not 96x96 are centre-cropped to a square and resized. The
    models were trained on 96x96 patches, so other inputs are outside what they
    were validated on.
    """
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    image = image.convert("RGB")
    if image.size != (PATCH_SIZE, PATCH_SIZE):
        side = min(image.size)
        left, top = (image.width - side) // 2, (image.height - side) // 2
        image = image.crop((left, top, left + side, top + side)).resize((PATCH_SIZE, PATCH_SIZE), Image.BICUBIC)
    return np.asarray(image, dtype=np.uint8)


class Predictor:
    """Loads every model in models/checkpoints.json whose weights are present."""

    def __init__(self, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        self.models: list[LoadedModel] = []
        for entry in manifest["models"]:
            weights = WEIGHTS_DIR / entry["file"]
            if not weights.exists():
                continue
            model = build_model(entry["model"], pretrained=False, image_size=entry["image_size"])
            model.backbone.load_state_dict(load_file(str(weights)))
            self.models.append(LoadedModel(entry["key"], entry["label"], entry["role"], model.to(self.device).eval()))
        if not self.models:
            raise FileNotFoundError(
                f"No model weights found in {WEIGHTS_DIR}. Run: python models/download_checkpoints.py"
            )

    def apply_stain(self, patch: np.ndarray, haematoxylin: float = 1.0, eosin: float = 1.0) -> np.ndarray:
        """Scale the haematoxylin and eosin concentration of a patch (1.0 leaves it unchanged)."""
        if haematoxylin == 1.0 and eosin == 1.0:
            return patch
        x = torch.from_numpy(np.array(patch)).permute(2, 0, 1)[None].float() / 255.0
        alpha = torch.tensor([[haematoxylin, eosin, 1.0]])
        out = scale_shift_stains(x, alpha, torch.zeros(1, 3))
        return (out[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)

    def predict(self, patch: np.ndarray, with_saliency: bool = True) -> list[Prediction]:
        """Score one prepared patch with every loaded model, plus their average."""
        x = torch.from_numpy(np.array(patch)).permute(2, 0, 1)[None].float().div(255.0).to(self.device)
        results = []
        for loaded in self.models:
            with torch.no_grad():
                prob = loaded.model(x).float().softmax(dim=1)[0, 1].item()
            # Block occlusion rather than Grad-CAM: the analysis (Table T8) found
            # Grad-CAM unreliable at this resolution, and occlusion works for the ViT too.
            heat = overlay(patch, block_map(occlusion_map(loaded.model, x)[0].cpu().numpy())) if with_saliency else None
            results.append(Prediction(loaded.key, loaded.label, loaded.role, prob, heat))
        robust = [r.prob_tumor for r in results if r.role == "robust"]
        if len(robust) > 1:
            results.append(Prediction("ensemble", "Average of the robust models", "robust", float(np.mean(robust)), None))
        return results


def sample_patches(directory: Path | None = None) -> list[dict]:
    """Bundled example patches with their hospital and label, for the app's gallery."""
    directory = directory or (PROJECT_ROOT / "data" / "samples")
    index = directory / "samples.json"
    if not index.exists():
        return []
    return [{**item, "path": str(directory / item["file"])} for item in json.loads(index.read_text(encoding="utf-8"))]
