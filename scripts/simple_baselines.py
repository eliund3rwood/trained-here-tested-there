"""Two trivial baselines that put the neural networks' results in context.

    constant        always predicts the majority training class
    colour only     logistic regression on six numbers per patch: the mean and
                    standard deviation of the haematoxylin, eosin and residual
                    stain channels. It sees no tissue structure at all.

The colour-only baseline answers a question central to this project: how far
can a classifier get from stain colour alone, and does that shortcut survive a
change of hospital?

Writes results/simple_baselines.json. The test hospital is evaluated only once
the protocol freeze has unlocked it.

Usage:
    python scripts/simple_baselines.py

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hospitalshift.data import Camelyon17, SplitArrays, is_test_unlocked
from hospitalshift.metrics import classification_metrics
from hospitalshift.stain import rgb_to_hed
from hospitalshift.utils import PROJECT_ROOT, write_json


@torch.no_grad()
def colour_features(split: SplitArrays, device: torch.device, batch: int = 4096) -> np.ndarray:
    """Mean and standard deviation of each stain channel, per patch: [n, 6]."""
    out = []
    for start in range(0, len(split), batch):
        x = torch.from_numpy(split.images[start : start + batch]).to(device).permute(0, 3, 1, 2).float().div_(255.0)
        hed = rgb_to_hed(x)
        out.append(torch.cat([hed.mean(dim=(2, 3)), hed.std(dim=(2, 3))], dim=1).cpu().numpy())
    return np.concatenate(out)


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = Camelyon17()
    train = dataset.load("train", rows=dataset.subset_rows("train", 100_000, seed=0))
    splits = ["id_val", "val"] + (["test"] if is_test_unlocked() else [])

    classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    classifier.fit(colour_features(train, device), train.labels)
    majority = int(np.bincount(train.labels).argmax())

    report = {"train_patches": len(train), "majority_class": majority, "constant": {}, "colour_logistic_regression": {}}
    for name in splits:
        split = dataset.load(name)
        constant_logits = np.zeros((len(split), 2), dtype=np.float32)
        constant_logits[:, majority] = 1.0
        report["constant"][name] = classification_metrics(constant_logits, split.labels)
        # Two-class logits [0, score]: softmax of these equals the model's probabilities,
        # without the -inf that predict_log_proba returns for probabilities that round to 0.
        score = classifier.decision_function(colour_features(split, device))
        logits = np.stack([np.zeros_like(score), score], axis=1)
        report["colour_logistic_regression"][name] = classification_metrics(logits, split.labels)
        print(
            f"{name:<7} constant acc {report['constant'][name]['accuracy']:.4f}   "
            f"colour-only acc {report['colour_logistic_regression'][name]['accuracy']:.4f}  "
            f"auroc {report['colour_logistic_regression'][name]['auroc']:.4f}"
        )
    write_json(PROJECT_ROOT / "results" / "simple_baselines.json", report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
