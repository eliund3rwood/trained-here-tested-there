"""Export the trained models used by the web app as safetensors files.

For each selected run this copies the best-epoch backbone weights from
checkpoints/<run_id>/best.pt to models/weights/<key>.safetensors and records
the file's size, SHA256 and source run in models/checkpoints.json. The weight
files are published as GitHub Release assets; models/download_checkpoints.py
fetches them using this manifest.

Usage (maintainer only; graders use download_checkpoints.py):
    python models/export_checkpoints.py --release-url https://github.com/<user>/<repo>/releases/download/v1.0

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hospitalshift.utils import CHECKPOINT_DIR, RUNS_DIR, read_json  # noqa: E402

MODELS_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = MODELS_DIR / "weights"

# key, run id, role, label shown in the app
EXPORTS = [
    ("resnet50_naive", "resnet50-none-s0", "naive", "ResNet-50, no augmentation (naive)"),
    ("resnet50_robust", "resnet50-geom_hed-s0", "robust", "ResNet-50, stain augmentation (robust)"),
    ("vit_small_dino_robust", "vit_small_dino-geom_hed-s0", "robust", "ViT-S/16 DINO, stain augmentation (robust)"),
]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--release-url", default="", help="base URL of the release that will host the files")
    args = parser.parse_args()

    WEIGHTS_DIR.mkdir(exist_ok=True)
    entries = []
    for key, run_id, role, label in EXPORTS:
        summary = read_json(RUNS_DIR / run_id / "summary.json")
        state = torch.load(CHECKPOINT_DIR / run_id / "best.pt", map_location="cpu", weights_only=True)
        backbone = {name.removeprefix("backbone."): tensor for name, tensor in state.items() if name.startswith("backbone.")}
        target = WEIGHTS_DIR / f"{key}.safetensors"
        save_file(backbone, str(target))
        entries.append(
            {
                "key": key,
                "label": label,
                "role": role,
                "model": summary["config"]["model"]["name"],
                "timm_name": summary["model_timm_name"],
                "image_size": summary["config"]["model"]["image_size"],
                "file": target.name,
                "bytes": target.stat().st_size,
                "sha256": sha256_of(target),
                "url": f"{args.release_url.rstrip('/')}/{target.name}" if args.release_url else "",
                "run_id": run_id,
                "validation_hospital_accuracy": summary["metrics"]["val"]["accuracy"],
            }
        )
        print(f"{target.name}: {target.stat().st_size / 1e6:.1f} MB")
    (MODELS_DIR / "checkpoints.json").write_text(json.dumps({"models": entries}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
