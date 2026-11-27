"""Ensemble of the final ResNet-50 and ViT-S/16, compared with each member.

Five seed-matched pairs (ResNet-50 seed s with ViT-S/16 seed s), each against
its own two members, plus same-architecture pairs as a control. Built entirely
from stored predictions; no GPU needed.

Outputs:
    results/tables/T9_ensemble.{csv,md}        mean ± sd over the five pairs
    results/tables/T9_ensemble_runs.csv        one row per pair and split
    results/tables/T9_ensemble_gain.{csv,md}   paired gain of the mixed ensemble over each member
    results/figures/F9_ensemble.png

Usage:
    python scripts/make_ensemble.py

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hospitalshift.analysis.ensemble import ensemble_metrics
from hospitalshift.data import METADATA_NAME, DEFAULT_DATA_DIR
from hospitalshift.plotting import COLORS, SPLIT_LABELS, apply_style, save_figure, save_table
from hospitalshift.utils import RUNS_DIR

SEEDS = (0, 1, 2, 3, 4)
RESNET = "resnet50-geom_hed-s{}"
VIT = "vit_small_dino-geom_hed-s{}"
CONFIGS = {
    "ResNet-50 alone": lambda s: [RESNET.format(s)],
    "ViT-S/16 alone": lambda s: [VIT.format(s)],
    "Two ResNet-50s (control)": lambda s: [RESNET.format(s), RESNET.format((s + 1) % 5)],
    "Two ViT-S/16s (control)": lambda s: [VIT.format(s), VIT.format((s + 1) % 5)],
    "ResNet-50 + ViT-S/16": lambda s: [RESNET.format(s), VIT.format(s)],
}
CONFIG_COLORS = dict(zip(CONFIGS, (COLORS["resnet50"], COLORS["vit_small_dino"], COLORS["resnet50"],
                                   COLORS["vit_small_dino"], COLORS["neutral"])))
TICK_LABELS = ("ResNet-50\nalone", "ViT-S/16\nalone", "2 ResNet-50s\n(control)", "2 ViT-S/16s\n(control)",
               "ResNet-50\n+ ViT-S/16")
METRICS = ("accuracy", "auroc", "ece", "nll", "worst_slide_accuracy")


def splits_available() -> list[str]:
    return [s for s in ("id_val", "val", "test")
            if all((RUNS_DIR / RESNET.format(k) / f"preds_{s}.npz").exists()
                   and (RUNS_DIR / VIT.format(k) / f"preds_{s}.npz").exists() for k in SEEDS)]


def main() -> int:
    apply_style()
    slides = pd.read_csv(DEFAULT_DATA_DIR / METADATA_NAME, usecols=["slide"])["slide"].to_numpy()
    splits = splits_available()
    records = []
    for split in splits:
        for seed in SEEDS:
            for name, members in CONFIGS.items():
                metrics = ensemble_metrics(members(seed), split, slides)
                records.append({"configuration": name, "pair": seed, "split": split,
                                **{m: metrics[m] for m in METRICS}})
    runs = pd.DataFrame(records)
    runs.to_csv(RUNS_DIR.parent / "tables" / "T9_ensemble_runs.csv", index=False)

    def fmt(values: pd.Series, scale: float) -> str:
        return f"{scale * values.mean():.2f} ± {scale * values.std(ddof=1):.2f}"

    rows = []
    for (split, name), group in runs.groupby(["split", "configuration"], sort=False):
        row = {"split": SPLIT_LABELS[split], "configuration": name}
        row.update({
            "accuracy (%)": fmt(group["accuracy"], 100),
            "AUROC (%)": fmt(group["auroc"], 100),
            "ECE (%)": fmt(group["ece"], 100),
            "NLL": fmt(group["nll"], 1),
            "worst-slide accuracy (%)": fmt(group["worst_slide_accuracy"], 100),
        })
        rows.append(row)
    table = pd.DataFrame(rows)
    save_table(table, "T9_ensemble")
    print(table.to_string(index=False))

    # Paired gain: each mixed pair against its own two members.
    wide = runs.pivot_table(index=["split", "pair"], columns="configuration", values=list(METRICS))
    gains = []
    for split in splits:
        part = wide.loc[split]
        for member in ("ResNet-50 alone", "ViT-S/16 alone"):
            diff = part[("accuracy", "ResNet-50 + ViT-S/16")] - part[("accuracy", member)]
            ece = part[("ece", "ResNet-50 + ViT-S/16")] - part[("ece", member)]
            gains.append({
                "split": SPLIT_LABELS[split], "compared with": member,
                "accuracy gain (points), mean": round(100 * diff.mean(), 2),
                "pairs where ensemble is more accurate": f"{int((diff > 0).sum())} of {len(diff)}",
                "ECE change (points), mean": round(100 * ece.mean(), 2),
            })
    gain = pd.DataFrame(gains)
    save_table(gain, "T9_ensemble_gain", float_format="%.2f")
    print("\n" + gain.to_string(index=False))

    unseen = [s for s in splits if s != "id_val"]
    fig, axes = plt.subplots(1, len(unseen), figsize=(5.2 * len(unseen), 3.8), sharey=False, squeeze=False)
    for ax, split in zip(axes[0], unseen):
        part = runs[runs["split"] == split]
        for x, name in enumerate(CONFIGS):
            values = 100 * part.loc[part["configuration"] == name, "accuracy"].to_numpy()
            color = CONFIG_COLORS[name]
            hollow = "control" in name
            ax.hlines(values.mean(), x - 0.15, x + 0.15, color=color, linewidth=2, zorder=2)
            ax.scatter(np.full(len(values), x), values, s=34, zorder=3, linewidth=1.2,
                       facecolor="white" if hollow else color, edgecolor=color)
        ax.set_xticks(range(len(CONFIGS)), list(TICK_LABELS), fontsize=8)
        ax.set_title(SPLIT_LABELS[split], fontsize=10)
        ax.set_ylabel("Accuracy (%)")
    fig.suptitle("Averaging a ResNet-50 and a ViT-S/16 (points: five seed pairs; hollow: same-architecture controls)",
                 fontsize=11, fontweight="bold", y=1.03)
    save_figure(fig, "F9_ensemble", runs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
