"""Tests for classification, calibration, and evaluation metrics.

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

import numpy as np

from hospitalshift.metrics import (
    best_threshold_accuracy,
    classification_metrics,
    clustered_bootstrap_ci,
    expected_calibration_error,
    group_accuracy,
)


def _logits(prob_tumor):
    prob_tumor = np.asarray(prob_tumor, dtype=np.float64)
    return np.stack([np.log(1 - prob_tumor), np.log(prob_tumor)], axis=1)


def test_basic_metrics_on_a_hand_checked_example():
    labels = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    metrics = classification_metrics(_logits([0.9, 0.8, 0.2, 0.1, 0.3, 0.6, 0.2, 0.1]), labels)
    assert np.isclose(metrics["accuracy"], 6 / 8)
    assert np.isclose(metrics["sensitivity"], 2 / 3)
    assert np.isclose(metrics["specificity"], 4 / 5)
    # 15 tumor/normal pairs: 12 ranked correctly and one tie (0.2 vs 0.2) counted as half.
    assert np.isclose(metrics["auroc"], 12.5 / 15)
    assert metrics["n"] == 8


def test_ece_is_zero_for_calibrated_and_large_for_overconfident_predictions():
    rng = np.random.default_rng(0)
    prob = np.full(20_000, 0.8)
    calibrated = (rng.random(20_000) < 0.8).astype(int)
    assert expected_calibration_error(prob, calibrated) < 0.02
    wrong_half = (rng.random(20_000) < 0.5).astype(int)
    assert expected_calibration_error(np.full(20_000, 0.99), wrong_half) > 0.4


def test_best_threshold_recovers_accuracy_lost_to_a_shifted_threshold():
    rng = np.random.default_rng(1)
    labels = np.repeat([0, 1], 500)
    # Perfect ranking, but every score sits below 0.5: accuracy at 0.5 is 50%.
    prob = np.where(labels == 1, 0.30, 0.10) + rng.uniform(-0.02, 0.02, 1000)
    assert np.isclose(classification_metrics(_logits(prob), labels)["accuracy"], 0.5)
    best, threshold = best_threshold_accuracy(prob, labels)
    assert np.isclose(best, 1.0) and 0.12 < threshold < 0.28


def test_group_accuracy_and_clustered_bootstrap():
    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(10), 200)
    labels = rng.integers(0, 2, 2000)
    prob = np.where(labels == 1, 0.9, 0.1)
    prob[groups == 0] = 1 - prob[groups == 0]  # one slide is entirely wrong
    logits = _logits(prob)
    per_group = group_accuracy(logits, labels, groups)
    assert per_group[0] == 0.0 and per_group[5] == 1.0
    low, high = clustered_bootstrap_ci(logits, labels, groups, n_boot=500)
    assert low < 0.9 < high
    assert high - low > 0.1  # far wider than a patch-level interval would be
