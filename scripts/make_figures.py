"""Build the result figures from stored run outputs.

Every figure is drawn from results/runs/ (summaries, training logs, stored
predictions) or from the dataset itself, and is saved to results/figures/ with
a CSV of the plotted numbers beside it. A figure is skipped, with a message, if
the runs it needs do not exist yet. Test-hospital data appears only after the
freeze has unlocked it.

Figures:
    F1  example patches from each hospital
    F2  training curves for the final CNN and ViT
    F3  augmentation ladder
    F4  architecture comparison

Error-analysis and saliency figures are produced by scripts/make_analysis.py.

Usage:
    python scripts/make_figures.py

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hospitalshift.data import Camelyon17, is_test_unlocked
from hospitalshift.plotting import (
    AUGMENT_LABELS,
    COLORS,
    MODEL_LABELS,
    SPLIT_LABELS,
    apply_style,
    save_figure,
)
from hospitalshift.utils import PROJECT_ROOT, RUNS_DIR

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from make_tables import load_family  # noqa: E402


def read_log(run_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training-loss records and per-epoch evaluation records of one run."""
    records = [json.loads(line) for line in (RUNS_DIR / run_id / "metrics.jsonl").read_text().splitlines()]
    frame = pd.DataFrame(records)
    return frame[frame["type"] == "train"], frame[frame["type"] == "eval"]


def figure_hospital_examples() -> None:
    dataset = Camelyon17()
    meta = dataset.meta
    hospitals = [0, 3, 4, 1] + ([2] if is_test_unlocked() else [])
    roles = {0: "training", 3: "training", 4: "training", 1: "unseen (validation)", 2: "unseen (test)"}
    rng = np.random.default_rng(0)
    per_class = 4
    fig, axes = plt.subplots(len(hospitals), 2 * per_class, figsize=(2 * per_class * 1.25, len(hospitals) * 1.4))
    for r, hospital in enumerate(hospitals):
        for c, tumor in enumerate([0] * per_class + [1] * per_class):
            members = np.flatnonzero((meta["center"].to_numpy() == hospital) & (meta["tumor"].to_numpy() == tumor))
            axes[r, c].imshow(dataset._patches[rng.choice(members)])
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            for spine in axes[r, c].spines.values():
                spine.set_visible(False)
        axes[r, 0].set_ylabel(f"Hospital {hospital}\n{roles[hospital]}", fontsize=8, rotation=0, ha="right", va="center")
    axes[0, per_class // 2].set_title("Normal tissue", loc="left")
    axes[0, per_class + per_class // 2].set_title("Tumor", loc="left")
    fig.suptitle("The same tissue types look different at each hospital", y=1.0, fontsize=11, fontweight="bold")
    save_figure(fig, "F1_hospital_examples")
    print("F1 written")


def figure_training_curves() -> None:
    arms = {"resnet50": "resnet50-geom_hed-s0", "vit_small_dino": "vit_small_dino-geom_hed-s0"}
    arms = {arm: run for arm, run in arms.items() if (RUNS_DIR / run / "metrics.jsonl").exists()}
    if not arms:
        print("F2 skipped: final models not trained yet")
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    plotted = []
    for arm, run_id in arms.items():
        train, evals = read_log(run_id)
        smooth = train["loss"].rolling(8, min_periods=1).mean()
        axes[0].plot(train["epoch"], smooth, color=COLORS[arm], label=MODEL_LABELS[arm])
        for split, style in (("id_val", "--"), ("val", "-")):
            part = evals[evals["split"] == split]
            axes[1].plot(
                part["epoch"], 100 * part["accuracy"], style, marker="o", color=COLORS[arm],
                label=f"{MODEL_LABELS[arm]}: {SPLIT_LABELS[split].lower()}",
            )
        plotted.append(train.assign(run_id=run_id)[["run_id", "epoch", "loss", "lr"]])
    axes[0].set(xlabel="Epoch", ylabel="Training loss (smoothed)", title="Training loss")
    axes[0].legend()
    axes[1].set(xlabel="Epoch", ylabel="Accuracy (%)", title="Validation accuracy at the end of each epoch")
    axes[1].xaxis.get_major_locator().set_params(integer=True)
    axes[1].legend(fontsize=8)
    save_figure(fig, "F2_training_curves", pd.concat(plotted))
    print("F2 written")


def _seed_strip(ax, positions, groups, column, color, offset=0.0, label=None) -> None:
    """Mean bar with every seed drawn as a point, so spread across seeds stays visible."""
    means = [100 * g[column].mean() for g in groups]
    ax.bar(np.asarray(positions) + offset, means, width=0.36, color=color, alpha=0.35, label=label)
    for x, g in zip(positions, groups):
        values = 100 * g[column].dropna().to_numpy()
        ax.scatter(np.full(len(values), x + offset), values, color=color, s=22, zorder=3, edgecolor="white", linewidth=0.5)


def figure_augmentation() -> None:
    runs = pd.concat([load_family("aug_ladder"), load_family("resnet50")], ignore_index=True)
    if runs.empty or runs["augment"].nunique() < 2:
        print("F3 skipped: augmentation ladder not complete")
        return
    runs = runs[runs["seed"].isin([0, 1, 2])]
    levels = [level for level in AUGMENT_LABELS if level in set(runs["augment"])]
    groups = [runs[runs["augment"] == level] for level in levels]
    positions = np.arange(len(levels))
    has_test = runs["test_accuracy"].notna().any()
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    _seed_strip(ax, positions, groups, "id_val_accuracy", COLORS["id_val"], -0.38 if has_test else -0.19, SPLIT_LABELS["id_val"])
    _seed_strip(ax, positions, groups, "val_accuracy", COLORS["val"], 0.0 if has_test else 0.19, SPLIT_LABELS["val"])
    if has_test:
        _seed_strip(ax, positions, groups, "test_accuracy", COLORS["test"], 0.38, SPLIT_LABELS["test"])
    ax.set_xticks(positions, [AUGMENT_LABELS[level] for level in levels])
    low = 100 * runs[["id_val_accuracy", "val_accuracy", "test_accuracy"]].min().min()
    ax.set(ylabel="Accuracy (%)", ylim=(max(45, low - 5), 100.5), title="Effect of augmentation on ResNet-50 (bars: mean; points: seeds)")
    ax.legend(loc="lower right")
    save_figure(fig, "F3_augmentation", runs[["run_id", "augment", "seed", "id_val_accuracy", "val_accuracy", "test_accuracy"]])
    print("F3 written")


def figure_architectures() -> None:
    runs = pd.concat([load_family(f) for f in ("resnet50", "vit", "densenet")], ignore_index=True)
    if runs.empty or runs["model"].nunique() < 2:
        print("F4 skipped: fewer than two architectures trained")
        return
    column = "test_accuracy" if runs["test_accuracy"].notna().any() else "val_accuracy"
    split = column.split("_")[0]
    models = list(dict.fromkeys(runs["model"]))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for position, model in enumerate(models):
        group = runs[runs["model"] == model]
        _seed_strip(axes[0], [position], [group], "id_val_accuracy", COLORS["id_val"], -0.19, SPLIT_LABELS["id_val"] if position == 0 else None)
        _seed_strip(axes[0], [position], [group], column, COLORS[split], 0.19, SPLIT_LABELS[split] if position == 0 else None)
        axes[1].scatter(
            group["train_images_per_s"].mean(), 100 * group[column].mean(), s=40 + 12 * group["parameters_M"].iloc[0],
            color=COLORS[model], label=f"{MODEL_LABELS[model]} ({group['parameters_M'].iloc[0]:.0f} M)", alpha=0.85,
        )
    axes[0].set_xticks(range(len(models)), [MODEL_LABELS[m] for m in models], fontsize=8)
    low = 100 * runs[["id_val_accuracy", column]].min().min()
    axes[0].set(ylabel="Accuracy (%)", ylim=(max(45, low - 5), 100.5), title="Accuracy by architecture (points: seeds)")
    axes[0].legend(loc="lower right")
    axes[1].set(
        xlabel="Training speed (images / s)", ylabel=f"{SPLIT_LABELS[split]} accuracy (%)",
        title="Accuracy against cost (marker area: parameters)",
    )
    axes[1].legend(fontsize=8)
    save_figure(fig, "F4_architectures", runs[["run_id", "model", "seed", "id_val_accuracy", column, "train_images_per_s", "parameters_M"]])
    print("F4 written")


def main() -> int:
    apply_style()
    figure_hospital_examples()
    figure_training_curves()
    figure_augmentation()
    figure_architectures()
    return 0


if __name__ == "__main__":
    sys.exit(main())
