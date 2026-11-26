"""Shared helpers: configuration, seeding, run directories and environment facts.

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import copy
import json
import random
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
RUNS_DIR = PROJECT_ROOT / "results" / "runs"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"


def load_yaml(path: Path | str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def deep_update(base: dict, override: dict) -> dict:
    """Return `base` with `override` merged in, recursing into nested dictionaries."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def set_nested(config: dict, dotted_key: str, value: Any) -> None:
    """Set config['a']['b'] from the key 'a.b'."""
    node = config
    *parents, leaf = dotted_key.split(".")
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = value


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def run_dir(run_id: str) -> Path:
    path = RUNS_DIR / run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def checkpoint_dir(run_id: str) -> Path:
    path = CHECKPOINT_DIR / run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def limit_gpu_memory(reserve_gb: float = 0.5) -> float:
    """Cap this process's GPU memory at what is currently free, minus a reserve.

    On Windows the NVIDIA driver can silently spill an over-full GPU into
    system memory, which makes training many times slower instead of failing.
    Capping the process turns that into an immediate out-of-memory error.
    Returns the cap in GB.
    """
    free, total = torch.cuda.mem_get_info()
    # Memory this process already holds counts as available to it.
    available = free + torch.cuda.memory_reserved()
    cap = max(available - reserve_gb * 2**30, 0.5 * total)
    torch.cuda.set_per_process_memory_fraction(min(cap / total, 1.0))
    return cap / 2**30
