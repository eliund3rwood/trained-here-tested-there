"""Tests for experiment expansion, the learning-rate schedule and the model factory.

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

import math

import pytest
import torch

from hospitalshift.experiments import expand_family, expand_queue
from hospitalshift.models import REGISTRY, build_model, count_parameters, freeze_backbone
from hospitalshift.train import learning_rate, resolve_config


def test_queue_run_ids_are_unique_and_ordered_by_tier():
    runs = expand_queue()
    ids = [run.run_id for run in runs]
    assert len(ids) == len(set(ids))
    tiers = [run.tier for run in runs]
    assert tiers == sorted(tiers), "all P0 runs must come before P1 runs"


def test_grid_expands_to_every_combination_and_seed():
    runs = expand_family("hp_resnet50")
    assert len(runs) == 6 * 2 * 1
    assert {run.config["optim"]["lr"] for run in runs} == {1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3}
    assert all(run.config["data"]["train_subset"] == 100_000 for run in runs)


def test_augmentation_ladder_and_cnn_arm_share_everything_but_the_augmentation():
    ladder = expand_family("aug_ladder")[0].config
    final = expand_family("resnet50")[0].config
    assert ladder["augment"]["level"] != final["augment"]["level"]
    for section in ("model", "optim", "train", "data"):
        assert ladder[section] == final[section]


def test_overrides_reach_nested_keys():
    config = resolve_config(None, {"optim.lr": 3e-5, "seed": 4})
    assert config["optim"]["lr"] == 3e-5 and config["seed"] == 4


def test_learning_rate_warms_up_then_decays_to_zero():
    cfg = {"lr": 1e-4, "schedule": "warmup_cosine", "warmup_fraction": 0.1}
    values = [learning_rate(step, 1000, cfg) for step in range(1000)]
    assert values[0] < values[50] < values[99]
    assert math.isclose(max(values), 1e-4, rel_tol=1e-6)
    assert values[-1] < 1e-8 + 1e-4 * 1e-4
    assert all(a >= b for a, b in zip(values[100:], values[101:]))
    assert learning_rate(500, 1000, {**cfg, "schedule": "none"}) == 1e-4


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_every_model_maps_a_96px_batch_to_two_logits(name):
    model = build_model(name, pretrained=False).eval()
    with torch.no_grad():
        x = torch.rand(2, 3, 96, 96)
        assert model(x).shape == (2, 2)
        assert model.embed(x).ndim == 2


def test_freezing_the_backbone_leaves_only_the_classifier_trainable():
    model = build_model("vit_small_dino", pretrained=False)
    freeze_backbone(model)
    head = sum(p.numel() for p in model.backbone.get_classifier().parameters())
    assert count_parameters(model, trainable_only=True) == head
