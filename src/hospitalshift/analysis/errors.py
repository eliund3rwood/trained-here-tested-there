"""Error analysis: where the classifiers fail at an unseen hospital, and why.

Four views of the same stored predictions:

    per-slide accuracy     are errors spread evenly or concentrated in a few slides?
    failure decomposition  is accuracy lost because the model can no longer rank
                           tumor above normal, or because its decision threshold
                           no longer sits in the right place?
    stain distance         do errors rise as a patch's stain moves away from what
                           the training hospitals looked like?
    confident failures     the patches the model got wrong with most confidence

These are descriptive analyses. An association between stain distance and
error does not show that stain is the only cause of the hospital shift.

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ..data import Camelyon17, SplitArrays
from ..metrics import best_threshold_accuracy, classification_metrics, softmax
from ..stain import rgb_to_hed
from ..utils import RUNS_DIR


def load_predictions(run_id: str, split: str) -> dict[str, np.ndarray]:
    """Stored logits, labels and metadata rows for one run and split."""
    with np.load(RUNS_DIR / run_id / f"preds_{split}.npz") as saved:
        logits = saved["logits"].astype(np.float32)
        labels = saved["labels"].astype(np.int64)
        rows = saved["rows"].astype(np.int64)
    prob = softmax(logits)[:, 1]
    return {"logits": logits, "labels": labels, "rows": rows, "prob": prob, "pred": (prob >= 0.5).astype(np.int64)}


def per_slide_table(run_ids: dict[str, list[str]], split: str, meta: pd.DataFrame) -> pd.DataFrame:
    """Accuracy, sensitivity and specificity of every run on every slide of a split.

    `run_ids` maps a display label (for example "No augmentation") to its seeds' run ids.
    """
    records = []
    for label, ids in run_ids.items():
        for run_id in ids:
            p = load_predictions(run_id, split)
            slides = meta["slide"].to_numpy()[p["rows"]]
            centers = meta["center"].to_numpy()[p["rows"]]
            for slide in np.unique(slides):
                m = slides == slide
                correct = p["pred"][m] == p["labels"][m]
                tumor, normal = p["labels"][m] == 1, p["labels"][m] == 0
                records.append(
                    {
                        "model": label,
                        "run_id": run_id,
                        "hospital": int(centers[m][0]),
                        "slide": int(slide),
                        "patches": int(m.sum()),
                        "accuracy": float(correct.mean()),
                        "sensitivity": float(correct[tumor].mean()) if tumor.any() else np.nan,
                        "specificity": float(correct[normal].mean()) if normal.any() else np.nan,
                    }
                )
    return pd.DataFrame(records)


def failure_decomposition(run_ids: dict[str, list[str]], splits: tuple[str, ...]) -> pd.DataFrame:
    """Accuracy at the default threshold versus the best achievable threshold, with AUROC.

    `threshold_loss` is the accuracy a model would regain if its threshold were
    re-tuned for that hospital: it measures miscalibration. What remains below
    the familiar-hospital accuracy is loss of ranking ability.
    """
    records = []
    for label, ids in run_ids.items():
        for run_id in ids:
            for split in splits:
                p = load_predictions(run_id, split)
                m = classification_metrics(p["logits"], p["labels"])
                best, threshold = best_threshold_accuracy(p["prob"], p["labels"])
                records.append(
                    {
                        "model": label,
                        "run_id": run_id,
                        "split": split,
                        "accuracy": m["accuracy"],
                        "best_threshold_accuracy": best,
                        "threshold_loss": best - m["accuracy"],
                        "best_threshold": threshold,
                        "auroc": m["auroc"],
                        "sensitivity": m["sensitivity"],
                        "specificity": m["specificity"],
                        "ece": m["ece"],
                    }
                )
    return pd.DataFrame(records)


def confusion_counts(run_id: str, split: str) -> pd.DataFrame:
    p = load_predictions(run_id, split)
    table = pd.crosstab(
        pd.Series(np.where(p["labels"] == 1, "tumor", "normal"), name="actual"),
        pd.Series(np.where(p["pred"] == 1, "tumor", "normal"), name="predicted"),
    )
    return table.reindex(index=["normal", "tumor"], columns=["normal", "tumor"], fill_value=0)


@torch.no_grad()
def stain_features(split: SplitArrays, device: torch.device, batch: int = 4096) -> np.ndarray:
    """Per-patch mean haematoxylin, eosin and residual concentration: [n, 3]."""
    out = []
    for start in range(0, len(split), batch):
        x = torch.from_numpy(split.images[start : start + batch]).to(device)
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
        out.append(rgb_to_hed(x).mean(dim=(2, 3)).cpu().numpy())
    return np.concatenate(out)


def stain_distance(features: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Mahalanobis distance of each patch's stain features from the reference distribution."""
    mean = reference.mean(axis=0)
    inverse = np.linalg.inv(np.cov(reference, rowvar=False))
    delta = features - mean
    return np.sqrt(np.einsum("ij,jk,ik->i", delta, inverse, delta))


def error_by_stain_distance(
    run_ids: dict[str, list[str]],
    split: SplitArrays,
    distance: np.ndarray,
    bins: int = 10,
) -> pd.DataFrame:
    """Error rate within equal-sized bins of stain distance, averaged over seeds."""
    edges = np.quantile(distance, np.linspace(0, 1, bins + 1))
    index = np.clip(np.digitize(distance, edges[1:-1]), 0, bins - 1)
    records = []
    for label, ids in run_ids.items():
        for run_id in ids:
            p = load_predictions(run_id, split.name)
            wrong = p["pred"] != p["labels"]
            for b in range(bins):
                m = index == b
                records.append(
                    {
                        "model": label,
                        "run_id": run_id,
                        "bin": b + 1,
                        "distance_low": float(edges[b]),
                        "distance_high": float(edges[b + 1]),
                        "median_distance": float(np.median(distance[m])),
                        "error_rate": float(wrong[m].mean()),
                        "patches": int(m.sum()),
                    }
                )
    return pd.DataFrame(records)


def confident_failures(run_id: str, split: SplitArrays, meta: pd.DataFrame, k: int = 8) -> dict[str, pd.DataFrame]:
    """The k most confident false negatives and false positives of one run.

    Each table gives the position in the split (to fetch the image), the slide,
    and the predicted tumor probability.
    """
    p = load_predictions(run_id, split.name)
    out = {}
    for name, mask, order in (
        ("false_negatives", (p["labels"] == 1) & (p["pred"] == 0), p["prob"]),
        ("false_positives", (p["labels"] == 0) & (p["pred"] == 1), -p["prob"]),
    ):
        candidates = np.flatnonzero(mask)
        chosen = candidates[np.argsort(order[candidates])[:k]]
        out[name] = pd.DataFrame(
            {
                "position": chosen,
                "slide": meta["slide"].to_numpy()[p["rows"][chosen]],
                "prob_tumor": p["prob"][chosen],
            }
        )
    return out


def seed_agreement(run_ids: list[str], split: str) -> dict[str, float]:
    """How consistent errors are across seeds of one configuration.

    Returns the share of patches wrong for every seed, wrong for at least one
    seed, and their ratio. A high ratio means errors are systematic (the same
    patches fail whatever the seed), not noise.
    """
    wrong = np.stack([(p := load_predictions(r, split))["pred"] != p["labels"] for r in run_ids])
    always, ever = wrong.all(axis=0).mean(), wrong.any(axis=0).mean()
    return {"wrong_all_seeds": float(always), "wrong_any_seed": float(ever), "ratio": float(always / max(ever, 1e-12))}


def training_stain_reference(dataset: Camelyon17, device: torch.device, n: int = 60_000, seed: int = 0) -> np.ndarray:
    """Stain features of a fixed slide-stratified sample of training patches."""
    rows = dataset.subset_rows("train", n, seed)
    return stain_features(dataset.load("train", rows=rows), device)
