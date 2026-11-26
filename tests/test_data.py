"""Tests for the split definition, leakage and the test-hospital gate.

Tests that need the packed dataset are skipped when it has not been prepared.

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

import numpy as np
import pandas as pd
import pytest

from hospitalshift.data import (
    ARRAY_NAME,
    DEFAULT_DATA_DIR,
    METADATA_NAME,
    PUBLISHED_COUNTS,
    Camelyon17,
    SplitArrays,
    assign_official_split,
    is_test_unlocked,
    make_loader,
)

needs_data = pytest.mark.skipif(
    not ((DEFAULT_DATA_DIR / ARRAY_NAME).exists() and (DEFAULT_DATA_DIR / METADATA_NAME).exists()),
    reason="packed dataset not present",
)


@pytest.fixture(scope="module")
def dataset():
    return Camelyon17()


def test_official_split_overrides_the_validation_and_test_hospitals():
    meta = pd.DataFrame({"split": [0, 1, 0, 1, 0, 1], "center": [0, 0, 1, 1, 2, 2]})
    assert list(assign_official_split(meta)) == ["train", "id_val", "val", "val", "test", "test"]


def test_loader_shuffles_and_covers_every_patch_once():
    n = 1000
    split = SplitArrays(
        "train", np.zeros((n, 96, 96, 3), np.uint8), np.arange(n) % 2, np.arange(n)
    )
    seen = [position for _, _, positions in make_loader(split, 64, shuffle=True, seed=3) for position in positions.tolist()]
    assert sorted(seen) == list(range(n))
    first_batch = next(iter(make_loader(split, 64, shuffle=True, seed=3)))[2].tolist()
    assert first_batch != list(range(64))
    again = next(iter(make_loader(split, 64, shuffle=True, seed=3)))[2].tolist()
    assert first_batch == again


@needs_data
def test_split_sizes_match_the_published_counts(dataset):
    for name, expected in PUBLISHED_COUNTS.items():
        assert len(dataset.rows(name)) == expected


@needs_data
def test_no_slide_or_patient_crosses_train_validation_hospital_and_test_hospital(dataset):
    meta = dataset.meta
    meta = meta.assign(patient_id=meta["center"].astype(str) + "_" + meta["patient"])
    groups = {
        "train": meta[meta["split"].isin(["train", "id_val"])],
        "val": meta[meta["split"] == "val"],
        "test": meta[meta["split"] == "test"],
    }
    for column in ("slide", "patient_id", "center"):
        values = {name: set(part[column]) for name, part in groups.items()}
        assert not values["train"] & values["val"]
        assert not values["train"] & values["test"]
        assert not values["val"] & values["test"]


@needs_data
def test_hospitals_are_assigned_as_in_the_wilds_definition(dataset):
    meta = dataset.meta
    assert set(meta.loc[meta["split"] == "train", "center"]) == {0, 3, 4}
    assert set(meta.loc[meta["split"] == "val", "center"]) == {1}
    assert set(meta.loc[meta["split"] == "test", "center"]) == {2}


@needs_data
def test_no_duplicate_patch_coordinates(dataset):
    assert not dataset.meta.duplicated(["patient", "node", "x_coord", "y_coord"]).any()


@needs_data
def test_test_hospital_is_locked_before_the_freeze(dataset):
    if is_test_unlocked():
        pytest.skip("freeze manifest exists; the test hospital is intentionally unlocked")
    with pytest.raises(PermissionError):
        dataset.load("test")


@needs_data
def test_subset_is_fixed_and_drawn_from_every_training_slide(dataset):
    a = dataset.subset_rows("train", 100_000, seed=0)
    b = dataset.subset_rows("train", 100_000, seed=0)
    assert np.array_equal(a, b)
    assert abs(len(a) - 100_000) < 100
    assert dataset.meta["slide"].to_numpy()[a].tolist() and len(set(dataset.meta["slide"].to_numpy()[a])) == 30
