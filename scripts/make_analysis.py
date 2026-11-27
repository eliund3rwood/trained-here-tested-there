"""Error analysis and saliency analysis for the naive and robust models.

"Naive" is ResNet-50 fine-tuned with no augmentation; "robust" is the same
model with flips, rotations and HED stain jitter. Both are compared on the
familiar hospitals and on an unseen hospital. Before the freeze the unseen
hospital is the validation hospital; afterwards the test hospital is added.

Outputs (results/tables and results/figures):
    T6a / F6a  per-slide accuracy
    T6b / F6b  failure decomposition: default threshold vs best threshold, AUROC
    T6c        confusion counts and agreement of errors across seeds
    T6d / F6c  error rate against stain distance from the training hospitals
    F6d        most confident failures
    T8  / F8   Grad-CAM and block occlusion: centre checks, grey-image control, example maps

Usage:
    python scripts/make_analysis.py

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from hospitalshift.analysis import errors, saliency
from hospitalshift.data import Camelyon17, is_test_unlocked
from hospitalshift.evaluate import load_trained
from hospitalshift.plotting import COLORS, SPLIT_LABELS, apply_style, save_figure, save_table
from hospitalshift.train import to_float
from hospitalshift.utils import RUNS_DIR, limit_gpu_memory

MODELS = {
    "ResNet-50, no augmentation (naive)": "resnet50-none",
    "ResNet-50, stain augmentation (robust)": "resnet50-geom_hed",
    "ViT-S/16 DINO, stain augmentation": "vit_small_dino-geom_hed",
}
MODEL_COLORS = dict(zip(MODELS, ("#7F7F7F", COLORS["resnet50"], COLORS["vit_small_dino"])))
SEEDS = (0, 1, 2)


def available_runs(split: str) -> dict[str, list[str]]:
    """Run ids per model that have stored predictions for `split`."""
    found = {}
    for label, prefix in MODELS.items():
        ids = [f"{prefix}-s{seed}" for seed in SEEDS if (RUNS_DIR / f"{prefix}-s{seed}" / f"preds_{split}.npz").exists()]
        if ids:
            found[label] = ids
    return found


def analysis_splits() -> list[str]:
    splits = ["id_val", "val"]
    if is_test_unlocked() and available_runs("test"):
        splits.append("test")
    return splits


def short(label: str) -> str:
    return label.split(",")[0] + (" naive" if "naive" in label else "")


def per_slide(dataset: Camelyon17, unseen: str) -> None:
    table = errors.per_slide_table(available_runs(unseen), unseen, dataset.meta)
    save_table(table, f"T6a_per_slide_{unseen}")
    mean = table.groupby(["model", "slide"], sort=False)["accuracy"].mean().reset_index()
    slides = sorted(mean["slide"].unique())
    fig, ax = plt.subplots(figsize=(9, 3.6))
    width = 0.8 / mean["model"].nunique()
    for i, (label, part) in enumerate(mean.groupby("model", sort=False)):
        part = part.set_index("slide").reindex(slides)
        ax.bar(np.arange(len(slides)) + i * width, 100 * part["accuracy"], width, color=MODEL_COLORS[label], label=label)
    ax.set_xticks(np.arange(len(slides)) + width * (mean["model"].nunique() - 1) / 2, [f"slide {s}" for s in slides], fontsize=8)
    ax.axhline(50, color="black", linewidth=0.8, linestyle=":")
    ax.set(ylabel="Accuracy (%)", ylim=(0, 104), title=f"Accuracy on each slide of the {SPLIT_LABELS[unseen].lower()} (mean of 3 seeds)")
    ax.legend(loc="lower left", fontsize=8)
    save_figure(fig, f"F6a_per_slide_{unseen}", mean)


def decomposition(splits: list[str]) -> None:
    runs = available_runs("val")
    table = errors.failure_decomposition(runs, tuple(splits))
    save_table(table, "T6b_failure_decomposition_runs")
    numeric = ["accuracy", "best_threshold_accuracy", "threshold_loss", "auroc", "sensitivity", "specificity", "ece"]
    summary = table.groupby(["model", "split"], sort=False)[numeric].mean().mul(100).round(2).reset_index()
    save_table(summary, "T6b_failure_decomposition", float_format="%.2f")

    # Dumbbells, not bars: the accuracy axis does not start at zero, and the
    # quantity of interest is the gap between the two points.
    fig, axes = plt.subplots(1, len(splits), figsize=(4.2 * len(splits), 3.6), sharey=True)
    low = max(40.0, np.floor(summary["accuracy"].min() - 1.5))
    for ax, split in zip(np.atleast_1d(axes), splits):
        part = summary[summary["split"] == split].reset_index(drop=True)
        for x, row in part.iterrows():
            color = MODEL_COLORS[row["model"]]
            ax.plot([x, x], [row["accuracy"], row["best_threshold_accuracy"]], color=color, linewidth=2, zorder=1)
            ax.scatter(x, row["accuracy"], color=color, s=48, zorder=3, edgecolor="white", linewidth=0.8,
                       label="threshold 0.5" if x == 0 else None)
            ax.scatter(x, row["best_threshold_accuracy"], facecolor="white", edgecolor=color, s=48, linewidth=1.6,
                       zorder=3, label="best threshold for this hospital" if x == 0 else None)
        ax.set_xticks(np.arange(len(part)), [short(m) for m in part["model"]], fontsize=8)
        ax.set_xlim(-0.6, len(part) - 0.4)
        ax.set_title(SPLIT_LABELS[split], fontsize=10)
        ax.set_ylim(low, 100.4)
    np.atleast_1d(axes)[0].set_ylabel("Accuracy (%)")
    np.atleast_1d(axes)[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("How much accuracy returns if the decision threshold is re-tuned? (mean of 3 seeds)", fontsize=11,
                 fontweight="bold", y=1.04)
    save_figure(fig, "F6b_failure_decomposition", summary)


def confusion_and_agreement(unseen: str) -> None:
    rows = []
    for label, ids in available_runs(unseen).items():
        counts = errors.confusion_counts(ids[0], unseen)
        agreement = errors.seed_agreement(ids, unseen) if len(ids) > 1 else {}
        rows.append(
            {
                "model": label,
                "true normal": int(counts.loc["normal", "normal"]),
                "false tumor": int(counts.loc["normal", "tumor"]),
                "missed tumor": int(counts.loc["tumor", "normal"]),
                "true tumor": int(counts.loc["tumor", "tumor"]),
                "wrong for every seed (%)": 100 * agreement.get("wrong_all_seeds", np.nan),
                "wrong for any seed (%)": 100 * agreement.get("wrong_any_seed", np.nan),
            }
        )
    save_table(pd.DataFrame(rows), f"T6c_confusion_{unseen}", float_format="%.2f")


def stain_distance(dataset: Camelyon17, unseen: str, device: torch.device) -> np.ndarray:
    reference = errors.training_stain_reference(dataset, device)
    split = dataset.load(unseen)
    distance = errors.stain_distance(errors.stain_features(split, device), reference)
    table = errors.error_by_stain_distance(available_runs(unseen), split, distance)
    mean = table.groupby(["model", "bin"], sort=False)[["error_rate", "median_distance"]].mean().reset_index()
    save_table(mean, f"T6d_error_by_stain_distance_{unseen}")

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for label, part in mean.groupby("model", sort=False):
        ax.plot(part["bin"], 100 * part["error_rate"], marker="o", color=MODEL_COLORS[label], label=label)
    ax.set(
        xlabel="Stain distance from the training hospitals (decile; 10 = most different)",
        ylabel="Error rate (%)",
        title=f"Errors on the {SPLIT_LABELS[unseen].lower()}, by stain distance",
    )
    ax.set_xticks(range(1, 11))
    ax.legend(fontsize=8)
    save_figure(fig, f"F6c_error_by_stain_distance_{unseen}", mean)
    return distance


def failure_gallery(dataset: Camelyon17, unseen: str, k: int = 8) -> None:
    runs = available_runs(unseen)
    split = dataset.load(unseen)
    labels = [label for label in runs if "ResNet" in label]
    fig, axes = plt.subplots(2 * len(labels), k, figsize=(k * 1.25, 2 * len(labels) * 1.5))
    for i, label in enumerate(labels):
        failures = errors.confident_failures(runs[label][0], split, dataset.meta, k)
        for j, (kind, title) in enumerate((("false_negatives", "missed tumor"), ("false_positives", "false alarm"))):
            row = 2 * i + j
            for c in range(k):
                ax = axes[row, c]
                ax.set_xticks([])
                ax.set_yticks([])
                if c < len(failures[kind]):
                    item = failures[kind].iloc[c]
                    ax.imshow(split.images[int(item["position"])])
                    ax.add_patch(plt.Rectangle((32, 32), 32, 32, fill=False, edgecolor="white", linewidth=0.8))
                    ax.set_xlabel(f"p(tumor)={item['prob_tumor']:.2f}\nslide {int(item['slide'])}", fontsize=6)
            axes[row, 0].set_ylabel(f"{short(label)}\n{title}", fontsize=7)
    fig.suptitle(
        f"Most confident errors on the {SPLIT_LABELS[unseen].lower()} (white box: the region the label describes)",
        fontsize=10, fontweight="bold",
    )
    fig.tight_layout()
    save_figure(fig, f"F6d_confident_failures_{unseen}")


def saliency_analysis(dataset: Camelyon17, splits: list[str], device: torch.device, n: int = 1500) -> None:
    """Grad-CAM (CNNs) and block occlusion (all models) on tumor patches.

    Occlusion is measured on the tumor margin (log-odds). A grey-image control
    shows how much structure Grad-CAM produces with no tissue at all.
    """
    rng = np.random.default_rng(0)
    records, examples = [], {}
    grey = torch.full((16, 3, 96, 96), 0.75, device=device)
    for split_name in splits:
        split = dataset.load(split_name)
        tumor_positions = rng.choice(np.flatnonzero(split.labels == 1), size=n, replace=False)
        # Display examples: one tumor patch from each of six different slides.
        slides = dataset.meta["slide"].to_numpy()[split.rows[tumor_positions]]
        shown = [tumor_positions[np.flatnonzero(slides == s)[0]] for s in sorted(set(slides))[:6]]
        images_u8 = torch.from_numpy(split.images[tumor_positions])
        shown_x = to_float(torch.from_numpy(split.images[shown]), device)
        for label, prefix in MODELS.items():
            for seed in SEEDS:
                run_id = f"{prefix}-s{seed}"
                if not (RUNS_DIR / run_id / "summary.json").exists():
                    continue
                model, _ = load_trained(run_id, device)
                is_cnn = model.spec.family == "cnn"
                mass, centre_drop, off_drop, margin = [], [], [], []
                for start in range(0, n, 250):
                    x = to_float(images_u8[start : start + 250], device)
                    if is_cnn:
                        mass.append(saliency.centre_mass(saliency.grad_cam(model, x)).cpu())
                    c, o = saliency.occlusion_drops(model, x)
                    centre_drop.append(c.cpu())
                    off_drop.append(o.cpu())
                    margin.append(saliency.tumor_margin(model, x).cpu())
                centre, off = torch.cat(centre_drop), torch.cat(off_drop)
                records.append(
                    {
                        "model": label,
                        "split": split_name,
                        "seed": seed,
                        "tumor_patches": n,
                        "gradcam_centre_mass": float(torch.cat(mass).mean()) if is_cnn else np.nan,
                        "gradcam_centre_mass_grey_image": float(saliency.centre_mass(saliency.grad_cam(model, grey)).mean()) if is_cnn else np.nan,
                        "mean_tumor_margin": float(torch.cat(margin).mean()),
                        "centre_occlusion_drop": float(centre.mean()),
                        "off_centre_occlusion_drop": float(off.mean()),
                        "centre_to_off_centre_ratio": float(centre.mean() / off.mean()),
                        "share_centre_most_important": float((centre > off).float().mean()),
                    }
                )
                if seed == 0:
                    examples[(split_name, label, "occlusion")] = saliency.occlusion_map(model, shown_x).cpu().numpy()
                    examples[(split_name, label, "probability")] = saliency.tumor_probability(model, shown_x).cpu().numpy()
                    if is_cnn:
                        examples[(split_name, label, "gradcam")] = saliency.grad_cam(model, shown_x).cpu().numpy()
                del model
                torch.cuda.empty_cache()
        examples[(split_name, "images")] = split.images[shown]

    table = pd.DataFrame(records)
    save_table(table, "T8_saliency_runs")
    summary = table.groupby(["model", "split"], sort=False).mean(numeric_only=True).drop(columns=["seed"]).reset_index()
    summary.insert(2, "uniform_map_centre_mass", 1 / 9)
    save_table(summary, "T8_saliency")

    unseen = splits[-1]
    cnn = [label for label in MODELS if "ResNet" in label]
    rows = [("Tumor patch", None, None)]
    rows += [(f"{short(label)}\nGrad-CAM", label, "gradcam") for label in cnn]
    rows += [(f"{short(label)}\nocclusion", label, "occlusion") for label in MODELS]
    images = examples[(unseen, "images")]
    fig, axes = plt.subplots(len(rows), len(images), figsize=(len(images) * 1.5, len(rows) * 1.55))
    for c in range(len(images)):
        for r, (name, label, kind) in enumerate(rows):
            ax = axes[r, c]
            if kind is None:
                ax.imshow(images[c])
                ax.add_patch(plt.Rectangle((32, 32), 32, 32, fill=False, edgecolor="white", linewidth=0.8))
            else:
                values = examples[(unseen, label, kind)][c]
                ax.imshow(saliency.overlay(images[c], values if kind == "gradcam" else saliency.block_map(values)))
                if kind == "occlusion":
                    ax.set_xlabel(f"p(tumor)={examples[(unseen, label, 'probability')][c]:.2f}", fontsize=6)
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(name, fontsize=7)
    fig.suptitle(
        f"What each model responds to, on tumor patches from the {SPLIT_LABELS[unseen].lower()}\n"
        "(white box: the labelled centre region; bright = removing this area lowers the tumor score most)",
        fontsize=9, fontweight="bold",
    )
    fig.tight_layout()
    save_figure(fig, f"F8_saliency_{unseen}")


def main() -> int:
    apply_style()
    if "ResNet-50, no augmentation (naive)" not in available_runs("val"):
        print("Analysis needs the naive and robust ResNet-50 runs; they are not complete yet.")
        return 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        limit_gpu_memory()
    dataset = Camelyon17()
    splits = analysis_splits()
    unseen = splits[-1]
    print(f"Analysing splits {splits}; unseen hospital under study: {unseen}")

    per_slide(dataset, unseen)
    decomposition(splits)
    confusion_and_agreement(unseen)
    stain_distance(dataset, unseen, device)
    failure_gallery(dataset, unseen)
    saliency_analysis(dataset, splits, device)
    print("Analysis tables and figures written to results/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
