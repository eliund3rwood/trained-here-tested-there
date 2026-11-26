"""Run the experiments in configs/queue.yaml, in order, in one process.

The queue is resumable: runs that already have a summary are skipped, and a run
that was interrupted restarts from its last completed epoch. After every run it
prints the measured duration and a projection for what is left, using measured
throughput from completed runs (or results/benchmark.json before any exist).

Usage:
    python scripts/run_queue.py --dry-run
    python scripts/run_queue.py --tiers P0
    python scripts/run_queue.py --only hp_resnet50 hp_vit

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path

from hospitalshift.data import PUBLISHED_COUNTS
from hospitalshift.experiments import Run, expand_queue
from hospitalshift.utils import PROJECT_ROOT, RUNS_DIR, read_json

BENCHMARK_PATH = PROJECT_ROOT / "results" / "benchmark.json"
LOG_PATH = PROJECT_ROOT / "logs" / "queue.jsonl"


def keep_awake(enable: bool) -> None:
    """Ask Windows not to sleep while this process is training (no system setting is changed)."""
    if sys.platform != "win32":
        return
    es_continuous, es_system_required = 0x80000000, 0x00000001
    flags = es_continuous | (es_system_required if enable else 0)
    ctypes.windll.kernel32.SetThreadExecutionState(flags)


def cost_key(config: dict) -> str:
    m, t = config["model"], config["train"]
    frozen = "-frozen" if m.get("freeze_backbone") else ""
    return f"{m['name']}@{m['image_size']}-bs{t['batch_size']}{frozen}"


def measured_rates() -> dict[str, dict]:
    """Training speed and validation time per cost key, from finished runs then the benchmark."""
    rates: dict[str, dict] = {}
    if BENCHMARK_PATH.exists():
        for key, entry in read_json(BENCHMARK_PATH).get("throughput", {}).items():
            rates[key] = {"images_per_s": entry["train_images_per_s"], "eval_s": entry["eval_seconds_per_pass"]}
    samples: dict[str, list] = {}
    for summary_path in RUNS_DIR.glob("*/summary.json"):
        s = read_json(summary_path)
        if s.get("train_images_per_s") and s.get("epochs_run"):
            samples.setdefault(cost_key(s["config"]), []).append(
                (s["train_images_per_s"], s["eval_seconds"] / s["epochs_run"])
            )
    for key, values in samples.items():
        rates[key] = {
            "images_per_s": sum(v[0] for v in values) / len(values),
            "eval_s": sum(v[1] for v in values) / len(values),
        }
    return rates


def estimate_seconds(run: Run, rates: dict[str, dict]) -> float | None:
    rate = rates.get(cost_key(run.config))
    if rate is None:
        return None
    patches = run.config["data"].get("train_subset") or PUBLISHED_COUNTS["train"]
    epochs = run.config["train"]["epochs"]
    # One extra validation pass writes the final predictions; 20 s covers model and data setup.
    return epochs * (patches / rate["images_per_s"] + rate["eval_s"]) + rate["eval_s"] + 20


def describe(pending: list[Run]) -> float:
    rates = measured_rates()
    total, unknown = 0.0, 0
    for run in pending:
        seconds = estimate_seconds(run, rates)
        if seconds is None:
            unknown += 1
            print(f"  {run.tier}  {run.run_id:<48}  (no measurement yet)")
        else:
            total += seconds
            print(f"  {run.tier}  {run.run_id:<48}  ~{seconds / 60:5.1f} min")
    finish = datetime.now() + timedelta(seconds=total)
    note = f" plus {unknown} unmeasured run(s)" if unknown else ""
    print(f"Pending: {len(pending)} runs, ~{total / 3600:.1f} h{note}; projected finish {finish:%a %H:%M}")
    return total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tiers", nargs="*", default=None, help="e.g. P0 P1 (default: all)")
    parser.add_argument("--only", nargs="*", default=None, help="restrict to these experiment families")
    parser.add_argument("--dry-run", action="store_true", help="list pending runs and projected time")
    args = parser.parse_args()

    runs = expand_queue(tuple(args.tiers) if args.tiers else None)
    if args.only:
        runs = [r for r in runs if r.family in args.only]
    pending = [r for r in runs if not (RUNS_DIR / r.run_id / "summary.json").exists()]
    print(f"{len(runs)} runs selected, {len(runs) - len(pending)} already complete")
    describe(pending)
    if args.dry_run or not pending:
        return 0

    from hospitalshift.train import DataCache, train_run  # imported late: loading torch is slow

    LOG_PATH.parent.mkdir(exist_ok=True)
    cache = DataCache()
    keep_awake(True)
    failures = 0
    try:
        for position, run in enumerate(pending, start=1):
            print(f"\n=== [{position}/{len(pending)}] {run.run_id} ===", flush=True)
            started = time.time()
            record = {"run_id": run.run_id, "started": datetime.now().isoformat(timespec="seconds")}
            try:
                summary = train_run(run.config, run.run_id, cache=cache)
                record.update(
                    status="ok",
                    seconds=round(time.time() - started, 1),
                    val_accuracy=summary["metrics"]["val"]["accuracy"],
                    id_val_accuracy=summary["metrics"]["id_val"]["accuracy"],
                )
                print(
                    f"done in {record['seconds'] / 60:.1f} min  "
                    f"val acc {record['val_accuracy']:.4f}  id_val acc {record['id_val_accuracy']:.4f}"
                )
            except Exception as error:  # keep the queue alive; the failure is logged and reported
                failures += 1
                record.update(status="failed", error=repr(error), seconds=round(time.time() - started, 1))
                traceback.print_exc()
            with LOG_PATH.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            remaining = [r for r in pending[position:] if not (RUNS_DIR / r.run_id / "summary.json").exists()]
            if remaining:
                rates = measured_rates()
                left = sum(estimate_seconds(r, rates) or 0 for r in remaining)
                finish = datetime.now() + timedelta(seconds=left)
                print(f"{len(remaining)} runs left, ~{left / 3600:.1f} h; projected finish {finish:%a %H:%M}", flush=True)
    finally:
        keep_awake(False)
    print(f"\nQueue finished with {failures} failed run(s).")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
