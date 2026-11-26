"""One plotting style and a few shared helpers, so every figure looks alike.

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .utils import PROJECT_ROOT  # noqa: E402

FIGURE_DIR = PROJECT_ROOT / "results" / "figures"
TABLE_DIR = PROJECT_ROOT / "results" / "tables"

# Colour-blind-safe palette (Okabe-Ito). Roles are fixed across all figures.
COLORS = {
    "id_val": "#0072B2",   # familiar hospitals
    "val": "#E69F00",      # unseen validation hospital
    "test": "#D55E00",     # unseen test hospital
    "resnet50": "#0072B2",
    "vit_small_dino": "#009E73",
    "vit_small_deit": "#56B4E9",
    "densenet121": "#CC79A7",
    "baseline": "#7F7F7F",
    "neutral": "#4D4D4D",
}

SPLIT_LABELS = {
    "id_val": "Familiar hospitals (validation)",
    "val": "Unseen hospital (validation)",
    "test": "Unseen hospital (test)",
}

MODEL_LABELS = {
    "resnet50": "ResNet-50",
    "vit_small_dino": "ViT-S/16 (DINO)",
    "vit_small_deit": "ViT-S/16 (DeiT)",
    "densenet121": "DenseNet-121",
    "baseline": "DenseNet-121 from scratch (published baseline config)",
}

AUGMENT_LABELS = {
    "none": "None",
    "geom": "Flips + rotations",
    "geom_color": "+ colour jitter",
    "geom_hed": "+ HED stain jitter",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "legend.frameon": False,
            "legend.fontsize": 9,
        }
    )


def save_figure(fig, name: str, data: pd.DataFrame | None = None) -> Path:
    """Save a figure as PNG and, beside it, the numbers it shows as CSV."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    if data is not None:
        data.to_csv(FIGURE_DIR / f"{name}.csv", index=False)
    return path


def save_table(table: pd.DataFrame, name: str, float_format: str = "%.4f") -> Path:
    """Save a table as CSV and as a Markdown file ready to paste into documentation."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLE_DIR / f"{name}.csv", index=False, float_format=float_format)
    header = "| " + " | ".join(str(c) for c in table.columns) + " |"
    rule = "|" + "|".join("---" for _ in table.columns) + "|"
    rows = []
    for record in table.itertuples(index=False):
        cells = [float_format % v if isinstance(v, float) else str(v) for v in record]
        rows.append("| " + " | ".join(cells) + " |")
    path = TABLE_DIR / f"{name}.md"
    path.write_text("\n".join([header, rule, *rows]) + "\n", encoding="utf-8")
    return path
