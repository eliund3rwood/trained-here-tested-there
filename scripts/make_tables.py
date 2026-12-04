"""Generate evaluation tables from the stored experiment summaries.

Reads results/runs/*/summary.json and writes CSV and Markdown tables to
results/tables/. Nothing is typed in by hand: a table row exists only if the
corresponding runs exist. Test-hospital columns appear once the runs have been
evaluated on the test split (after the freeze).

Tables:
    T2  hyperparameter grid (validation only)
    T3  augmentation ladder
    T4  architecture comparison
    T1b reference baselines against the published number

Usage:
    python scripts/make_tables.py

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from hospitalshift.experiments import expand_family
from hospitalshift.plotting import AUGMENT_LABELS, MODEL_LABELS, save_table
from hospitalshift.utils import CONFIG_DIR, RUNS_DIR, read_json

SPLITS = ("id_val", "val", "test")


def load_family(family: str) -> pd.DataFrame:
    """One row per finished run of an experiment family, with flattened metrics."""
    if not (CONFIG_DIR / f"{family}.yaml").exists():
        return pd.DataFrame()
    records = []
    for run in expand_family(family):
        path = RUNS_DIR / run.run_id / "summary.json"
        if not path.exists():
            continue
        s = read_json(path)
        record = {
            "run_id": run.run_id,
            "family": family,
            "seed": run.seed,
            "model": s["config"]["model"]["name"],
            "augment": s["config"]["augment"]["level"],
            "lr": s["config"]["optim"]["lr"],
            "weight_decay": s["config"]["optim"]["weight_decay"],
            "best_epoch": s["best_epoch"],
            "epochs_run": s["epochs_run"],
            "parameters_M": s["parameters"] / 1e6,
            "train_images_per_s": s["train_images_per_s"],
            "peak_vram_gb": s["peak_vram_gb"],
            "minutes": s["wall_seconds"] / 60,
        }
        for split in SPLITS:
            for metric in ("accuracy", "auroc", "sensitivity", "specificity", "ece"):
                value = s["metrics"].get(split, {}).get(metric)
                record[f"{split}_{metric}"] = np.nan if value is None else value
        records.append(record)
    return pd.DataFrame(records)


def mean_std(values: pd.Series, scale: float = 100.0) -> str:
    values = values.dropna()
    if values.empty:
        return "—"
    if len(values) == 1:
        return f"{scale * values.iloc[0]:.1f}"
    return f"{scale * values.mean():.1f} ± {scale * values.std(ddof=1):.1f}"


def summarize(runs: pd.DataFrame, by: list[str], metrics: dict[str, str]) -> pd.DataFrame:
    """Mean ± standard deviation over seeds for each group, with the number of seeds."""
    rows = []
    for key, group in runs.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        row["seeds"] = len(group)
        for column, title in metrics.items():
            row[title] = mean_std(group[column])
        rows.append(row)
    return pd.DataFrame(rows)


ACCURACY_COLUMNS = {
    "id_val_accuracy": "Familiar hospitals acc. (%)",
    "val_accuracy": "Unseen hospital (val) acc. (%)",
    "test_accuracy": "Unseen hospital (test) acc. (%)",
}


def table_hyperparameters() -> None:
    for family, arm in (("hp_resnet50", "resnet50"), ("hp_vit", "vit_small_dino")):
        runs = load_family(family)
        if runs.empty:
            continue
        table = runs[["lr", "weight_decay", "id_val_accuracy", "val_accuracy", "val_auroc", "minutes"]].copy()
        table = table.sort_values(["lr", "weight_decay"]).reset_index(drop=True)
        table.insert(0, "model", MODEL_LABELS[arm])
        for column in ("id_val_accuracy", "val_accuracy", "val_auroc"):
            table[column] = (100 * table[column]).round(2)
        table["minutes"] = table["minutes"].round(1)
        table["selected"] = np.where(table["val_accuracy"] == table["val_accuracy"].max(), "yes", "")
        table = table.rename(
            columns={
                "lr": "learning rate",
                "weight_decay": "weight decay",
                "id_val_accuracy": "familiar hospitals acc. (%)",
                "val_accuracy": "unseen hospital (val) acc. (%)",
                "val_auroc": "unseen hospital (val) AUROC (%)",
            }
        )
        save_table(table, f"T2_hyperparameters_{arm}", float_format="%.5g")
        print(f"T2 ({arm})\n{table.to_string(index=False)}\n")


def table_augmentation() -> None:
    runs = pd.concat([load_family("aug_ladder"), load_family("resnet50")], ignore_index=True)
    if runs.empty:
        return
    runs = runs[runs["seed"].isin([0, 1, 2])]  # the ladder is compared on three matched seeds
    order = [level for level in AUGMENT_LABELS if level in set(runs["augment"])]
    runs["augment"] = pd.Categorical(runs["augment"], categories=order, ordered=True)
    table = summarize(
        runs.sort_values("augment"), ["augment"], {**ACCURACY_COLUMNS, "val_auroc": "Unseen (val) AUROC (%)"}
    )
    table["augment"] = table["augment"].map(AUGMENT_LABELS)
    table = table.rename(columns={"augment": "Augmentation"})
    save_table(table, "T3_augmentation")
    runs.drop(columns=["family"]).to_csv(RUNS_DIR.parent / "tables" / "T3_augmentation_runs.csv", index=False)
    print(f"T3\n{table.to_string(index=False)}\n")


def table_architectures() -> None:
    runs = pd.concat([load_family(f) for f in ("resnet50", "vit", "densenet")], ignore_index=True)
    if runs.empty:
        return
    table = summarize(
        runs,
        ["model"],
        {
            **ACCURACY_COLUMNS,
            "val_auroc": "Unseen (val) AUROC (%)",
            "test_auroc": "Unseen (test) AUROC (%)",
            "val_ece": "Unseen (val) ECE (%)",
            "test_ece": "Unseen (test) ECE (%)",
        },
    )
    cost = runs.groupby("model", sort=False).agg(
        params=("parameters_M", "first"), speed=("train_images_per_s", "mean"), vram=("peak_vram_gb", "max")
    )
    table["Parameters (M)"] = table["model"].map(cost["params"]).round(1)
    table["Training speed (img/s)"] = table["model"].map(cost["speed"]).round(0)
    table["Peak VRAM (GB)"] = table["model"].map(cost["vram"]).round(1)
    table["model"] = table["model"].map(MODEL_LABELS)
    table = table.rename(columns={"model": "Architecture"})
    save_table(table, "T4_architectures", float_format="%.1f")
    runs.drop(columns=["family"]).to_csv(RUNS_DIR.parent / "tables" / "T4_architectures_runs.csv", index=False)
    print(f"T4\n{table.to_string(index=False)}\n")


def table_ablation() -> None:
    """T5: 2x2 ablation on ViT-S/16, initial checkpoint x frozen or fine-tuned backbone."""
    parts = []
    for family, mode in (("ablation_finetune", "Full fine-tune"), ("ablation_probe", "Frozen backbone (linear probe)")):
        runs = load_family(family)
        if not runs.empty:
            parts.append(runs.assign(training=mode))
    if not parts:
        return
    runs = pd.concat(parts, ignore_index=True)
    table = summarize(runs, ["model", "training"], {**ACCURACY_COLUMNS, "val_auroc": "Unseen (val) AUROC (%)"})
    table["model"] = table["model"].map(MODEL_LABELS)
    table = table.rename(columns={"model": "Checkpoint", "training": "Training"})
    save_table(table, "T5_ablation")
    runs.drop(columns=["family"]).to_csv(RUNS_DIR.parent / "tables" / "T5_ablation_runs.csv", index=False)
    print(f"T5\n{table.to_string(index=False)}\n")


def table_baselines() -> None:
    runs = load_family("baseline")
    if runs.empty:
        return
    ours = summarize(runs, ["model"], ACCURACY_COLUMNS)
    ours["model"] = "DenseNet-121 from scratch, published config (this repository)"
    hed = load_family("baseline_hed")
    if not hed.empty:
        hed = summarize(hed, ["model"], ACCURACY_COLUMNS)
        hed["model"] = "Same, + flips, rotations and HED stain jitter (this repository)"
        ours = pd.concat([ours, hed], ignore_index=True)
    published = {"model": "Published: ERM, DenseNet-121 from scratch (Koh et al., 2021)", "seeds": 10}
    published.update(
        {
            ACCURACY_COLUMNS["id_val_accuracy"]: "93.2 ± 5.2",
            ACCURACY_COLUMNS["val_accuracy"]: "84.9 ± 3.1",
            ACCURACY_COLUMNS["test_accuracy"]: "70.3 ± 6.4",
        }
    )
    simple_rows = []
    simple_path = RUNS_DIR.parent / "simple_baselines.json"
    if simple_path.exists():
        simple = read_json(simple_path)
        for key, name in (
            ("constant", "Constant prediction (majority class)"),
            ("color_logistic_regression", "Color only: logistic regression on stain statistics"),
        ):
            row = {"model": name, "seeds": 1}
            for split, title in zip(SPLITS, ACCURACY_COLUMNS.values()):
                row[title] = f"{100 * simple[key][split]['accuracy']:.1f}" if split in simple[key] else "—"
            simple_rows.append(row)
    table = pd.concat([pd.DataFrame(simple_rows + [published]), ours], ignore_index=True).rename(columns={"model": "Model"})
    save_table(table, "T1b_baselines")
    print(f"T1b\n{table.to_string(index=False)}\n")


def main() -> int:
    pd.set_option("display.width", 220)
    table_hyperparameters()
    table_augmentation()
    table_architectures()
    table_ablation()
    table_baselines()
    return 0


if __name__ == "__main__":
    sys.exit(main())
