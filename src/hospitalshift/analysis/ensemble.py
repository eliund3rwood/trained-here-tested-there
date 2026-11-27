"""Probability-averaging ensembles built from stored predictions.

An ensemble here averages the tumor probabilities of its members. No model is
retrained: members are read from the cached logits of finished runs, so the
analysis costs no GPU time and uses exactly the predictions reported elsewhere.

Two kinds of pair are compared, so that a gain can be attributed correctly:

    mixed    one ResNet-50 and one ViT-S/16 (different architectures)
    same     two seeds of one architecture (a control: does any second model
             help as much, or does the gain need a different architecture?)

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import numpy as np

from ..metrics import classification_metrics, group_accuracy
from .errors import load_predictions


def average_logits(run_ids: list[str], split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean tumor probability of several runs, returned as two-class log-probabilities.

    Returns (logits, labels, rows). Every member must cover the same patches in
    the same order; this is checked rather than assumed.
    """
    members = [load_predictions(run_id, split) for run_id in run_ids]
    for other in members[1:]:
        if not np.array_equal(other["rows"], members[0]["rows"]):
            raise ValueError(f"members of {run_ids} were evaluated on different patches of {split}")
    prob = np.clip(np.mean([m["prob"] for m in members], axis=0), 1e-7, 1 - 1e-7)
    logits = np.log(np.stack([1 - prob, prob], axis=1))
    return logits, members[0]["labels"], members[0]["rows"]


def ensemble_metrics(run_ids: list[str], split: str, slides_of_row: np.ndarray) -> dict[str, float]:
    """Scalar metrics and worst-slide accuracy of the ensemble of `run_ids` (one run gives that run alone)."""
    logits, labels, rows = average_logits(run_ids, split)
    metrics = classification_metrics(logits, labels)
    metrics["worst_slide_accuracy"] = min(group_accuracy(logits, labels, slides_of_row[rows]).values())
    return metrics
