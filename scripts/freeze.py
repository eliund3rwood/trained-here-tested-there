"""Freeze the experimental protocol and unlock the test hospital.

Until this script has run, hospitalshift.data refuses to load the test split.
The script records the current commit and the complete list of run ids defined
by configs/queue.yaml. Only those runs may be evaluated on the test hospital,
and their configurations must not change afterwards.

It refuses to run if configs/ or src/ have uncommitted changes, so the commit
it records really is the code and configuration that produced the test numbers.

Usage:
    python scripts/freeze.py --note "recipe chosen from validation-hospital results"

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime

from hospitalshift.data import FREEZE_PATH
from hospitalshift.experiments import expand_queue
from hospitalshift.utils import PROJECT_ROOT, git_commit, write_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--note", required=True, help="why the protocol is being frozen now")
    args = parser.parse_args()

    if FREEZE_PATH.exists():
        print(f"{FREEZE_PATH} already exists; the protocol is frozen and cannot be frozen again.")
        return 1

    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--", "configs", "src"],
        cwd=PROJECT_ROOT, capture_output=True, text=True, check=True,
    ).stdout.strip()
    if dirty:
        print("Commit these changes before freezing:\n" + dirty)
        return 1

    runs = expand_queue()
    manifest = {
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "note": args.note,
        "model_selection": "best epoch by accuracy on the validation hospital (hospital 1)",
        "run_ids": [run.run_id for run in runs],
        "tiers": {run.run_id: run.tier for run in runs},
    }
    write_json(FREEZE_PATH, manifest)
    print(f"Froze {len(runs)} runs at commit {manifest['git_commit'][:10]}. The test hospital is now readable.")
    print("Commit configs/FREEZE.json next.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
