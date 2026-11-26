"""Evaluate trained runs on any split and store predictions and metrics.

Evaluating on the test hospital requires the freeze manifest written by
scripts/freeze.py, and the run must be listed in it. This keeps test data from
influencing any design decision: the recipe is fixed first, then tested.

Usage:
    python -m hospitalshift.evaluate --run-id resnet50-geom_hed-s0 --split val
    python -m hospitalshift.evaluate --frozen --split test

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from .data import SplitArrays, freeze_manifest, is_test_unlocked
from .metrics import (
    best_threshold_accuracy,
    classification_metrics,
    clustered_bootstrap_ci,
    group_accuracy,
    softmax,
)
from .models import PatchClassifier, build_model
from .train import DataCache, predict, save_predictions
from .utils import CHECKPOINT_DIR, RUNS_DIR, read_json, write_json


def load_trained(run_id: str, device: torch.device) -> tuple[PatchClassifier, dict]:
    """Rebuild a run's model and load its selected (best-epoch) weights."""
    summary = read_json(RUNS_DIR / run_id / "summary.json")
    m_cfg = summary["config"]["model"]
    model = build_model(
        m_cfg["name"],
        pretrained=False,
        image_size=m_cfg["image_size"],
        drop_rate=m_cfg["drop_rate"],
        drop_path_rate=m_cfg["drop_path_rate"],
    )
    state = torch.load(CHECKPOINT_DIR / run_id / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval(), summary


def detailed_metrics(logits: np.ndarray, split: SplitArrays, slides: np.ndarray) -> dict:
    """Scalar metrics plus per-slide accuracy, a slide-clustered interval and threshold analysis."""
    metrics = classification_metrics(logits, split.labels)
    per_slide = group_accuracy(logits, split.labels, slides)
    low, high = clustered_bootstrap_ci(logits, split.labels, slides)
    best_accuracy, best_threshold = best_threshold_accuracy(softmax(logits)[:, 1], split.labels)
    metrics.update(
        per_slide_accuracy=per_slide,
        worst_slide_accuracy=min(per_slide.values()),
        accuracy_ci95_slide_bootstrap=[low, high],
        best_threshold_accuracy=best_accuracy,
        best_threshold=best_threshold,
    )
    return metrics


def evaluate_run(run_id: str, split_name: str, cache: DataCache, device: torch.device) -> dict:
    if split_name == "test":
        if not is_test_unlocked():
            raise PermissionError("The test hospital is locked until scripts/freeze.py has been run.")
        if run_id not in freeze_manifest()["run_ids"]:
            raise PermissionError(f"{run_id} is not in the freeze manifest and may not be tested.")
    model, summary = load_trained(run_id, device)
    split = cache.get(split_name)
    logits = predict(model, split, summary["config"]["train"]["eval_batch_size"], device)
    save_predictions(RUNS_DIR / run_id, split, logits)
    slides = cache.dataset.meta["slide"].to_numpy()[split.rows]
    metrics = detailed_metrics(logits, split, slides)
    summary["metrics"][split_name] = metrics
    write_json(RUNS_DIR / run_id / "summary.json", summary)
    del model
    torch.cuda.empty_cache()
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained runs on a split.")
    parser.add_argument("--run-id", nargs="*", default=[])
    parser.add_argument("--frozen", action="store_true", help="evaluate every run in the freeze manifest")
    parser.add_argument("--split", default="val", choices=["id_val", "val", "test"])
    args = parser.parse_args()

    run_ids = list(args.run_id)
    if args.frozen:
        run_ids += [r for r in freeze_manifest()["run_ids"] if (RUNS_DIR / r / "summary.json").exists()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = DataCache()
    for run_id in run_ids:
        metrics = evaluate_run(run_id, args.split, cache, device)
        print(f"{run_id:<48} {args.split} acc {metrics['accuracy']:.4f}  auroc {metrics['auroc']:.4f}")


if __name__ == "__main__":
    main()
