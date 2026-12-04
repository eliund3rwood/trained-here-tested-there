"""E0: check that the training pipeline is correct, then measure what it costs.

Correctness checks (the only hard gates before the experiment queue runs):
    1. A single batch can be overfit to near-zero loss.
    2. Training on shuffled labels leaves validation accuracy near 50%.
    3. Training on the true labels of the same subset is far above chance.

Cost measurement, per model arm: 300 optimization steps through the full
pipeline (array gather, transfer, GPU augmentation, resize, forward, backward),
one complete validation pass over both validation splits, and a checkpoint
write. Results go to results/benchmark.json, which scripts/run_queue.py uses to
project how long the queue will take.

Usage:
    python scripts/benchmark.py

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import shutil
import sys
import time

import torch
import torch.nn.functional as F

from hospitalshift.data import PUBLISHED_COUNTS
from hospitalshift.models import build_model
from hospitalshift.train import DataCache, resolve_config, to_float, train_run
from hospitalshift.utils import CHECKPOINT_DIR, CONFIG_DIR, PROJECT_ROOT, RUNS_DIR, write_json

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from run_queue import cost_key  # noqa: E402

PREFIX = "_bench-"

ARMS = {
    "resnet50": (None, {"model.name": "resnet50"}, 300),
    "vit_small_dino": (None, {"model.name": "vit_small_dino", "model.drop_path_rate": 0.1}, 300),
    "densenet121": (None, {"model.name": "densenet121"}, 300),
    "baseline": (CONFIG_DIR / "baseline.yaml", {}, 1200),
}


def scratch_run(run_id: str, config: dict, cache: DataCache) -> dict:
    """Run under a throwaway id and remove its outputs afterwards."""
    for root in (RUNS_DIR, CHECKPOINT_DIR):
        shutil.rmtree(root / run_id, ignore_errors=True)
    try:
        return train_run(config, run_id, cache=cache, verbose=False)
    finally:
        for root in (RUNS_DIR, CHECKPOINT_DIR):
            shutil.rmtree(root / run_id, ignore_errors=True)


def overfit_single_batch(cache: DataCache, steps: int = 80) -> dict:
    device = torch.device("cuda")
    train = cache.get("train")
    images = to_float(torch.from_numpy(train.images[:64].copy()), device)
    labels = torch.from_numpy(train.labels[:64]).to(device)
    model = build_model("resnet50", pretrained=True).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    first = last = None
    for _ in range(steps):
        loss = F.cross_entropy(model(images), labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        first = loss.item() if first is None else first
        last = loss.item()
    del model, optimizer
    torch.cuda.empty_cache()
    return {"first_loss": round(first, 4), "final_loss": round(last, 5), "passed": last < 0.05}


def main() -> int:
    cache = DataCache()
    report: dict = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__}
    report_path = PROJECT_ROOT / "results" / "benchmark.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    print("Check 1: overfit a single batch")
    report["overfit_single_batch"] = overfit_single_batch(cache)
    print("  ", report["overfit_single_batch"])
    write_json(report_path, report)

    small = {"data.train_subset": 30000, "train.epochs": 1, "augment.level": "geom", "optim.lr": 1e-4}
    print("Check 2: shuffled labels should give ~50% validation accuracy")
    shuffled = scratch_run(PREFIX + "shuffled", resolve_config(None, {**small, "data.shuffle_labels": True}), cache)
    print("Check 3: true labels on the same subset should be far above chance")
    real = scratch_run(PREFIX + "real", resolve_config(None, small), cache)
    report["label_shuffle"] = {
        "shuffled_id_val_accuracy": shuffled["metrics"]["id_val"]["accuracy"],
        "shuffled_val_accuracy": shuffled["metrics"]["val"]["accuracy"],
        "true_label_id_val_accuracy": real["metrics"]["id_val"]["accuracy"],
        "true_label_val_accuracy": real["metrics"]["val"]["accuracy"],
    }
    report["label_shuffle"]["passed"] = (
        0.40 <= shuffled["metrics"]["id_val"]["accuracy"] <= 0.60
        and real["metrics"]["id_val"]["accuracy"] >= 0.85
    )
    print("  ", report["label_shuffle"])
    write_json(report_path, report)

    print("Throughput per arm")
    report["throughput"] = {}
    for arm, (config_path, overrides, steps) in ARMS.items():
        config = resolve_config(config_path, {**overrides, "train.epochs": 1, "train.max_steps": steps})
        started = time.time()
        summary = scratch_run(PREFIX + arm, config, cache)
        full = resolve_config(config_path, overrides)
        epochs = full["train"]["epochs"]
        per_pass = summary["eval_seconds"]  # one validation pass over both validation splits
        projected = epochs * (PUBLISHED_COUNTS["train"] / summary["train_images_per_s"] + per_pass) + 20
        report["throughput"][cost_key(full)] = {
            "arm": arm,
            "train_images_per_s": summary["train_images_per_s"],
            "eval_seconds_per_pass": round(per_pass, 1),
            "peak_vram_gb": summary["peak_vram_gb"],
            "benchmark_wall_seconds": round(time.time() - started, 1),
            "epochs_in_full_run": epochs,
            "projected_full_run_minutes": round(projected / 60, 1),
        }
        print(f"  {cost_key(full):<32}", report["throughput"][cost_key(full)])
        write_json(report_path, report)

    report["all_checks_passed"] = bool(
        report["overfit_single_batch"]["passed"] and report["label_shuffle"]["passed"]
    )
    write_json(report_path, report)
    print("\nall checks passed:", report["all_checks_passed"])
    return 0 if report["all_checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
