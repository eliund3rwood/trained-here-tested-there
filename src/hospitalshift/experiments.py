"""Expand experiment files into concrete runs.

An experiment file in configs/ has four parts:

    name:     run-id template, e.g. "aug-{augment.level}"
    defaults: overrides applied on top of configs/base.yaml
    grid:     optional mapping of dotted keys to lists; every combination is run
    seeds:    list of seeds; "-s<seed>" is appended to each run id

configs/queue.yaml lists the experiment files in the order they should run.

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

from .utils import CONFIG_DIR, deep_update, load_yaml, set_nested


@dataclass
class Run:
    run_id: str
    family: str
    tier: str
    config: dict
    grid_point: dict
    seed: int


def _get_nested(config: dict, dotted_key: str):
    node = config
    for part in dotted_key.split("."):
        node = node[part]
    return node


def _format_value(value) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def expand_family(family: str, tier: str = "") -> list[Run]:
    """All runs defined by configs/<family>.yaml."""
    spec = load_yaml(CONFIG_DIR / f"{family}.yaml")
    base = deep_update(load_yaml(CONFIG_DIR / "base.yaml"), spec.get("defaults", {}))
    grid = spec.get("grid", {})
    keys = list(grid)
    runs = []
    for values in itertools.product(*(grid[k] for k in keys)):
        point = dict(zip(keys, values))
        for seed in spec.get("seeds", [0]):
            config = deep_update(base, {})
            for key, value in point.items():
                set_nested(config, key, value)
            config["seed"] = seed
            fields = {k: _format_value(_get_nested(config, k)) for k in _template_keys(spec["name"])}
            run_id = spec["name"]
            for key, text in fields.items():
                run_id = run_id.replace("{" + key + "}", text)
            runs.append(Run(f"{run_id}-s{seed}", family, tier, config, point, seed))
    return runs


def _template_keys(template: str) -> list[str]:
    keys, rest = [], template
    while "{" in rest:
        start = rest.index("{")
        end = rest.index("}", start)
        keys.append(rest[start + 1 : end])
        rest = rest[end + 1 :]
    return keys


def expand_queue(tiers: tuple[str, ...] | None = None) -> list[Run]:
    """All runs in configs/queue.yaml, in priority order, optionally filtered by tier."""
    runs = []
    for entry in load_yaml(CONFIG_DIR / "queue.yaml")["experiments"]:
        if tiers and entry["tier"] not in tiers:
            continue
        family_runs = expand_family(entry["family"], entry["tier"])
        if "seeds" in entry:  # the queue may schedule a subset of a family's seeds
            family_runs = [r for r in family_runs if r.seed in entry["seeds"]]
        runs.extend(family_runs)
    seen, unique = set(), []
    for run in runs:
        if run.run_id not in seen:
            seen.add(run.run_id)
            unique.append(run)
    return unique
