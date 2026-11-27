"""Counterfactual stain analysis: how predictions respond when only the colour changes.

Three interventions, each on fixed random samples of patches, for the naive
ResNet-50 (no augmentation), the robust ResNet-50 (stain augmentation) and the
ViT-S/16 (stain augmentation), three seeds each:

    T10a / F10a  stain sweep: familiar-hospital patches with haematoxylin or
                 eosin concentration scaled from 0.5x to 2x
    T10b / F10b  stain transfer: familiar-hospital patches recoloured to each
                 hospital's stain profile, reported by the hospital each patch
                 came from (recolouring a hospital as itself is the identity,
                 so the diagonal is the no-change control); and unseen-hospital
                 patches recoloured to the average training-hospital profile
    T10c         greyscale: colour removed

"Changed answers" is the share of patches whose predicted class differs from
the prediction on the unedited patch. Every edit leaves the label unchanged.

Usage:
    python scripts/make_counterfactual.py

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from hospitalshift.analysis import counterfactual as cf
from hospitalshift.data import Camelyon17, is_test_unlocked
from hospitalshift.evaluate import load_trained
from hospitalshift.plotting import COLORS, apply_style, save_figure, save_table
from hospitalshift.utils import RUNS_DIR, limit_gpu_memory

MODELS = {
    "ResNet-50, no augmentation (naive)": "resnet50-none",
    "ResNet-50, stain augmentation (robust)": "resnet50-geom_hed",
    "ViT-S/16 DINO, stain augmentation": "vit_small_dino-geom_hed",
}
MODEL_COLORS = dict(zip(MODELS, ("#7F7F7F", COLORS["resnet50"], COLORS["vit_small_dino"])))
SEEDS = (0, 1, 2)
FACTORS = (0.5, 0.65, 0.8, 1.0, 1.25, 1.5, 2.0)
HOSPITAL_NAMES = {0: "hospital 0 (train)", 3: "hospital 3 (train)", 4: "hospital 4 (train)",
                  1: "hospital 1 (val)", 2: "hospital 2 (test)"}
N = 4000
BATCH = 500


@torch.no_grad()
def tumor_probability(model, images_u8: torch.Tensor, device: torch.device) -> np.ndarray:
    """p(tumor) for uint8 images [B, 3, 96, 96] held on the CPU, moved to the GPU one batch at a time."""
    out = []
    for start in range(0, len(images_u8), BATCH):
        x = images_u8[start : start + BATCH].to(device).float().div_(255.0)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out.append(model(x).float().softmax(dim=1)[:, 1].cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def edited(images: torch.Tensor, edit) -> torch.Tensor:
    """Apply an edit batch by batch; the result is stored as uint8 on the CPU, like the dataset.

    Keeping 27 edited sets as float32 on the GPU would need about 12 GB.
    """
    parts = [edit(images[s : s + BATCH], s) for s in range(0, len(images), BATCH)]
    return torch.cat([(p.clamp(0, 1) * 255).round().to(torch.uint8).cpu() for p in parts])


def short_label(label: str) -> str:
    return {"ResNet-50, no augmentation (naive)": "ResNet-50, naive",
            "ResNet-50, stain augmentation (robust)": "ResNet-50, stain augmentation",
            "ViT-S/16 DINO, stain augmentation": "ViT-S/16 DINO, stain augmentation"}[label]


def sample(dataset: Camelyon17, split: str, device: torch.device, seed: int = 0):
    rows = dataset.rows(split)
    rows = np.sort(np.random.default_rng(seed).choice(rows, size=N, replace=False))
    data = dataset.load(split, rows=rows)
    centers = dataset.meta["center"].to_numpy()[rows]
    return cf.to_tensor(data.images, device), data.labels, centers, data.images


def main() -> int:
    apply_style()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        limit_gpu_memory()
    dataset = Camelyon17()
    profiles = cf.hospital_profiles(dataset, device)
    train_mean = torch.stack([profiles[h]["mean"] for h in (0, 3, 4)]).mean(dim=0)
    train_std = torch.stack([profiles[h]["std"] for h in (0, 3, 4)]).mean(dim=0)
    save_table(pd.DataFrame([{"hospital": HOSPITAL_NAMES[h], "haematoxylin mean": float(p["mean"][0]),
                              "eosin mean": float(p["mean"][1]), "haematoxylin spread": float(p["std"][0]),
                              "eosin spread": float(p["std"][1])} for h, p in profiles.items()]),
               "T10_stain_profiles", float_format="%.4f")

    def source_profile(centers: np.ndarray):
        mean = torch.stack([profiles[int(c)]["mean"] for c in centers])
        std = torch.stack([profiles[int(c)]["std"] for c in centers])
        return mean, std

    familiar, familiar_y, familiar_c, familiar_u8 = sample(dataset, "id_val", device)
    unseen_splits = ["val"] + (["test"] if is_test_unlocked() else [])
    unseen = {s: sample(dataset, s, device) for s in unseen_splits}

    # Every edited input set is built once and shared by all nine models.
    # Each condition: (edited uint8 images on the CPU, labels, the split whose unedited
    # prediction it is compared with). "original" conditions come first in each split.
    f_mean, f_std = source_profile(familiar_c)
    conditions: dict[tuple, tuple[torch.Tensor, np.ndarray, str]] = {}
    conditions[("original", "id_val", "")] = (edited(familiar, lambda x, s: x), familiar_y, "id_val")
    for stain in cf.STAINS:
        for factor in FACTORS:
            conditions[("sweep", stain, factor)] = (
                edited(familiar, lambda x, s, st=stain, f=factor: cf.scale_stain(x, st, f)), familiar_y, "id_val")
    for hospital in HOSPITAL_NAMES:
        conditions[("transfer", "id_val", hospital)] = (
            edited(familiar, lambda x, s, h=hospital: cf.transfer_stain(
                x, f_mean[s : s + BATCH], f_std[s : s + BATCH], profiles[h]["mean"], profiles[h]["std"])),
            familiar_y, "id_val")
    conditions[("greyscale", "id_val", "")] = (edited(familiar, lambda x, s: cf.greyscale(x)), familiar_y, "id_val")
    for split, (x_u, y_u, c_u, _) in unseen.items():
        u_mean, u_std = source_profile(c_u)
        conditions[("original", split, "")] = (edited(x_u, lambda x, s: x), y_u, split)
        conditions[("to_training_profile", split, "")] = (
            edited(x_u, lambda x, s, m=u_mean, d=u_std: cf.transfer_stain(
                x, m[s : s + BATCH], d[s : s + BATCH], train_mean, train_std)), y_u, split)
        conditions[("greyscale", split, "")] = (edited(x_u, lambda x, s: cf.greyscale(x)), y_u, split)
    del familiar, unseen
    torch.cuda.empty_cache()

    records, transfer_cells, example_probs = [], [], {}
    for label, prefix in MODELS.items():
        for seed in SEEDS:
            run_id = f"{prefix}-s{seed}"
            if not (RUNS_DIR / run_id / "summary.json").exists():
                continue
            model, _ = load_trained(run_id, device)
            unedited = {}
            for key, (x, y, reference) in conditions.items():
                prob = tumor_probability(model, x, device)
                if key[0] == "original":
                    unedited[reference] = prob >= 0.5
                ref_pred = unedited[reference]
                pred = prob >= 0.5
                records.append({
                    "model": label, "seed": seed, "intervention": key[0], "source": key[1], "setting": key[2],
                    "accuracy": float((pred == y).mean()),
                    "changed_answers": float((pred != ref_pred).mean()),
                    "mean_p_tumor_on_normal": float(prob[y == 0].mean()),
                    "mean_p_tumor_on_tumor": float(prob[y == 1].mean()),
                })
                if key[0] == "transfer":
                    # Split by the hospital each patch came from: recolouring a hospital
                    # to its own profile is the identity, so the diagonal is the control.
                    for hospital in (0, 3, 4):
                        m = familiar_c == hospital
                        transfer_cells.append({
                            "model": label, "seed": seed, "from": hospital, "to": key[2],
                            "accuracy": float((pred[m] == y[m]).mean()),
                            "changed_answers": float((pred[m] != ref_pred[m]).mean()),
                        })
                if seed == 0 and key[0] == "transfer":
                    example_probs[(label, key[2])] = prob
            del model
            torch.cuda.empty_cache()

    runs = pd.DataFrame(records)
    runs.to_csv(RUNS_DIR.parent / "tables" / "T10_counterfactual_runs.csv", index=False)
    value_cols = ["accuracy", "changed_answers", "mean_p_tumor_on_normal", "mean_p_tumor_on_tumor"]
    mean = runs.groupby(["model", "intervention", "source", "setting"], sort=False)[value_cols].mean().reset_index()
    sd = runs.groupby(["model", "intervention", "source", "setting"], sort=False)["accuracy"].std(ddof=1).values
    mean["accuracy_sd"] = sd
    pct = ["accuracy", "accuracy_sd", "changed_answers"]
    mean[pct] = (100 * mean[pct]).round(2)

    sweep = mean[mean["intervention"] == "sweep"].rename(columns={"source": "stain", "setting": "factor"})
    save_table(sweep.drop(columns=["intervention"]), "T10a_stain_sweep", float_format="%.3f")
    transfer = mean[mean["intervention"].isin(["original", "transfer", "to_training_profile"])].copy()
    transfer["setting"] = transfer["setting"].map(lambda h: HOSPITAL_NAMES.get(h, h) if h != "" else "")
    save_table(transfer, "T10b_stain_transfer", float_format="%.3f")
    grey = mean[mean["intervention"].isin(["original", "greyscale"])]
    save_table(grey, "T10c_greyscale", float_format="%.3f")
    print(transfer[["model", "intervention", "source", "setting", "accuracy", "accuracy_sd", "changed_answers"]]
          .to_string(index=False))
    print(grey[["model", "intervention", "source", "accuracy", "changed_answers"]].to_string(index=False))

    # F10a: accuracy against stain factor.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, stain in zip(axes, cf.STAINS):
        part = sweep[sweep["stain"] == stain]
        for label, rows in part.groupby("model", sort=False):
            ax.errorbar(rows["factor"], rows["accuracy"], yerr=rows["accuracy_sd"], marker="o", markersize=5,
                        capsize=2, linewidth=2, color=MODEL_COLORS[label], label=label)
        ax.axvline(1.0, color="black", linewidth=0.8, linestyle=":")
        ax.set_xscale("log", base=2)
        ax.set_xticks(FACTORS, [f"{f:g}x" for f in FACTORS])
        ax.minorticks_off()
        ax.set(xlabel=f"{stain.capitalize()} concentration (1x = unedited)", title=f"Scaling {stain}")
    axes[0].set_ylabel("Accuracy on familiar-hospital patches (%)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Same tissue, different stain strength (mean ± sd of 3 seeds)", fontsize=11, fontweight="bold",
                 y=1.03)
    save_figure(fig, "F10a_stain_sweep", sweep)

    # T10b matrix and F10b: share of answers changed, by source and target hospital.
    cells = pd.DataFrame(transfer_cells)
    cells.to_csv(RUNS_DIR.parent / "tables" / "T10b_transfer_matrix_runs.csv", index=False)
    matrix = cells.groupby(["model", "from", "to"], sort=False)[["accuracy", "changed_answers"]].mean().reset_index()
    matrix[["accuracy", "changed_answers"]] *= 100
    wide = matrix.pivot_table(index=["model", "from"], columns="to", values="changed_answers", sort=False)
    wide = wide[list(HOSPITAL_NAMES)].rename(columns=lambda h: f"as {HOSPITAL_NAMES[h]}").reset_index()
    wide["from"] = wide["from"].map(lambda h: f"hospital {h}")
    save_table(wide, "T10b_transfer_matrix_changed_answers", float_format="%.2f")
    print(wide.to_string(index=False))

    targets = list(HOSPITAL_NAMES)
    vmax = max(1.0, matrix["changed_answers"].max())
    fig, axes = plt.subplots(1, len(MODELS), figsize=(4.3 * len(MODELS), 2.9), sharey=True)
    for ax, label in zip(axes, MODELS):
        grid = (matrix[matrix["model"] == label].pivot(index="from", columns="to", values="changed_answers")
                .reindex(index=[0, 3, 4], columns=targets))
        ax.imshow(grid.to_numpy(), cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
        for r in range(grid.shape[0]):
            for c in range(grid.shape[1]):
                value = grid.iat[r, c]
                ax.text(c, r, f"{value:.1f}", ha="center", va="center", fontsize=8,
                        color="white" if value > 0.6 * vmax else "black")
        ax.set_xticks(range(len(targets)), [HOSPITAL_NAMES[h].replace(" (", "\n(") for h in targets], fontsize=7)
        ax.set_yticks(range(3), [f"hospital {h}" for h in (0, 3, 4)], fontsize=8)
        ax.set_title(short_label(label), fontsize=9)
        ax.grid(False)
        ax.set_xlabel("recoloured as")
    axes[0].set_ylabel("patch from")
    fig.suptitle("Answers changed (%) when familiar-hospital tissue is recoloured as another hospital\n"
                 "(diagonal: recoloured as its own hospital, the no-change control; mean of 3 seeds)",
                 fontsize=10, fontweight="bold", y=1.13)
    save_figure(fig, "F10b_stain_transfer", matrix)

    # F10c: two example patches recoloured to every hospital, with naive and robust p(tumor).
    tumor_i = int(np.flatnonzero(familiar_y == 1)[0])
    normal_i = int(np.flatnonzero(familiar_y == 0)[0])
    shown_models = [m for m in MODELS if "ResNet" in m]
    fig, axes = plt.subplots(2, len(HOSPITAL_NAMES), figsize=(len(HOSPITAL_NAMES) * 1.7, 4.3))
    for r, (i, kind) in enumerate(((normal_i, "normal"), (tumor_i, "tumor"))):
        for c, hospital in enumerate(HOSPITAL_NAMES):
            image = conditions[("transfer", "id_val", hospital)][0][i].permute(1, 2, 0).numpy()
            ax = axes[r, c]
            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
            probs = [example_probs[(m, hospital)][i] for m in shown_models]
            ax.set_xlabel(f"naive {probs[0]:.2f} · robust {probs[1]:.2f}", fontsize=6.5)
            if r == 0:
                ax.set_title(HOSPITAL_NAMES[hospital], fontsize=8)
            if c == 0:
                ax.set_ylabel(f"{kind} patch", fontsize=8)
    fig.suptitle("One patch, recoloured as each hospital (numbers: p(tumor), naive and robust ResNet-50)",
                 fontsize=9, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "F10c_stain_transfer_examples")
    return 0


if __name__ == "__main__":
    sys.exit(main())
