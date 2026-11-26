"""Evaluation metrics for binary tumor classification.

Accuracy is the official Camelyon17-WILDS metric. AUROC measures ranking
quality independently of the decision threshold, sensitivity and specificity
separate the two clinically different error types, and expected calibration
error (ECE) measures whether confidence can be trusted.

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def expected_calibration_error(prob_tumor: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    """Gap between confidence and accuracy, averaged over equal-width confidence bins."""
    pred = (prob_tumor >= 0.5).astype(np.int64)
    confidence = np.where(pred == 1, prob_tumor, 1 - prob_tumor)
    correct = (pred == labels).astype(np.float64)
    edges = np.linspace(0.5, 1.0, bins + 1)
    index = np.clip(np.digitize(confidence, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        members = index == b
        if members.any():
            ece += members.mean() * abs(correct[members].mean() - confidence[members].mean())
    return float(ece)


def classification_metrics(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """All scalar metrics for one set of predictions."""
    prob = softmax(logits)[:, 1]
    pred = (prob >= 0.5).astype(np.int64)
    positive, negative = labels == 1, labels == 0
    eps = 1e-12
    nll = -np.mean(np.log(np.where(positive, prob, 1 - prob) + eps))
    return {
        "accuracy": float((pred == labels).mean()),
        "auroc": float(roc_auc_score(labels, prob)) if positive.any() and negative.any() else float("nan"),
        "sensitivity": float(pred[positive].mean()) if positive.any() else float("nan"),
        "specificity": float((1 - pred[negative]).mean()) if negative.any() else float("nan"),
        "ece": expected_calibration_error(prob, labels),
        "nll": float(nll),
        "n": int(len(labels)),
    }


def group_accuracy(logits: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> dict[int, float]:
    """Accuracy within each group (for example each whole-slide image)."""
    pred = logits.argmax(axis=1)
    return {int(g): float((pred[groups == g] == labels[groups == g]).mean()) for g in np.unique(groups)}


def best_threshold_accuracy(prob_tumor: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """The highest accuracy reachable by moving the decision threshold, and that threshold.

    Comparing this with accuracy at 0.5 separates two failure types: a model
    that still ranks tumor above normal but is miscalibrated at a new hospital
    recovers accuracy here, whereas one whose ranking is broken does not.
    """
    order = np.argsort(prob_tumor)
    sorted_prob, sorted_labels = prob_tumor[order], labels[order]
    # Predict tumor for everything above position i: errors are positives below, negatives above.
    positives_below = np.concatenate([[0], np.cumsum(sorted_labels)])
    negatives_above = np.concatenate([[0], np.cumsum(1 - sorted_labels[::-1])])[::-1]
    correct = len(labels) - positives_below - negatives_above
    best = int(np.argmax(correct))
    if best == 0:
        threshold = 0.0
    elif best == len(labels):
        threshold = 1.0
    else:
        threshold = float((sorted_prob[best - 1] + sorted_prob[best]) / 2)
    return float(correct[best] / len(labels)), threshold


def clustered_bootstrap_ci(
    logits: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Confidence interval for accuracy from resampling whole groups (slides).

    Patches from one slide are strongly correlated, so resampling patches would
    give intervals that are far too narrow. Resampling slides respects that.
    """
    correct = (logits.argmax(axis=1) == labels).astype(np.float64)
    unique = np.unique(groups)
    sums = np.array([correct[groups == g].sum() for g in unique])
    counts = np.array([(groups == g).sum() for g in unique])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(unique), size=(n_boot, len(unique)))
    accuracies = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    lo, hi = np.quantile(accuracies, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)
