"""Camelyon17-WILDS data access: official split, test gate, and batch loading.

The split follows the official WILDS definition (Koh et al., ICML 2021):
training and in-distribution validation patches come from hospitals 0, 3 and 4,
the out-of-distribution validation set is hospital 1, and the test set is
hospital 2. Model selection uses hospital 1. Hospital 2 can only be loaded
after scripts/freeze.py has written the freeze manifest.

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler

PATCH_SIZE = 96
ARRAY_NAME = "patches_u8.npy"
METADATA_NAME = "metadata.csv"

VAL_CENTER = 1
TEST_CENTER = 2
SPLITS = ("train", "id_val", "val", "test")

# Split sizes published in the WILDS paper (Koh et al., 2021, Appendix E).
PUBLISHED_COUNTS = {"train": 302_436, "id_val": 33_560, "val": 34_904, "test": 85_054}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed"
FREEZE_PATH = PROJECT_ROOT / "configs" / "FREEZE.json"


def assign_official_split(meta: pd.DataFrame) -> np.ndarray:
    """Return the official split name for every row of the raw metadata.

    The raw `split` column only separates train (0) from in-distribution
    validation (1). The WILDS loader then reassigns every patch from the
    validation hospital and the test hospital, and the same is done here.
    """
    split = np.where(meta["split"].to_numpy() == 0, "train", "id_val").astype(object)
    center = meta["center"].to_numpy()
    split[center == VAL_CENTER] = "val"
    split[center == TEST_CENTER] = "test"
    return split


def split_table(meta: pd.DataFrame) -> pd.DataFrame:
    """Summarise each split: patches, share, slides, hospitals, tumor fraction."""
    rows = []
    for name in SPLITS:
        part = meta[meta["split"] == name]
        rows.append(
            {
                "split": name,
                "patches": len(part),
                "share_%": round(100 * len(part) / len(meta), 1),
                "published": PUBLISHED_COUNTS[name],
                "matches": len(part) == PUBLISHED_COUNTS[name],
                "slides": part["slide"].nunique(),
                "hospitals": ",".join(str(c) for c in sorted(part["center"].unique())),
                "tumor_frac": round(float(part["tumor"].mean()), 4),
            }
        )
    return pd.DataFrame(rows)


def is_test_unlocked() -> bool:
    """The test hospital is readable only after the freeze manifest exists."""
    return FREEZE_PATH.exists()


def freeze_manifest() -> dict:
    return json.loads(FREEZE_PATH.read_text())


@dataclass
class SplitArrays:
    """Pixels and labels for one split, with their row indices in the full table."""

    name: str
    images: np.ndarray  # uint8 [n, 96, 96, 3]
    labels: np.ndarray  # int64 [n]
    rows: np.ndarray  # int64 [n], index into the metadata table

    def __len__(self) -> int:
        return len(self.labels)


class Camelyon17:
    """Read access to the packed dataset."""

    def __init__(self, data_dir: Path | str = DEFAULT_DATA_DIR):
        self.data_dir = Path(data_dir)
        self.meta = pd.read_csv(self.data_dir / METADATA_NAME, dtype={"patient": "str"})
        self._patches = np.load(self.data_dir / ARRAY_NAME, mmap_mode="r")
        if len(self.meta) != len(self._patches):
            raise RuntimeError("metadata.csv and patches_u8.npy disagree on the number of patches")

    def rows(self, split: str) -> np.ndarray:
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}")
        return np.flatnonzero(self.meta["split"].to_numpy() == split)

    def subset_rows(self, split: str, n: int, seed: int) -> np.ndarray:
        """A fixed random subset of `split`, drawn proportionally from every slide."""
        rows = self.rows(split)
        slides = self.meta["slide"].to_numpy()[rows]
        rng = np.random.default_rng(seed)
        chosen = []
        for slide in np.unique(slides):
            members = rows[slides == slide]
            take = max(1, round(n * len(members) / len(rows)))
            chosen.append(rng.choice(members, size=min(take, len(members)), replace=False))
        return np.sort(np.concatenate(chosen))

    def load(self, split: str, rows: np.ndarray | None = None, in_memory: bool = True) -> SplitArrays:
        """Load a split (or the given rows of it). The test split needs the freeze manifest."""
        if split == "test" and not is_test_unlocked():
            raise PermissionError(
                "The test hospital is locked. Run scripts/freeze.py once the training "
                "recipe is final; test data must not influence any design decision."
            )
        rows = self.rows(split) if rows is None else np.asarray(rows)
        images = self._patches[rows] if in_memory else _LazyRows(self._patches, rows)
        labels = self.meta["tumor"].to_numpy()[rows].astype(np.int64)
        return SplitArrays(split, images, labels, rows)


class _LazyRows:
    """Index a memory-mapped array through a row subset without copying it."""

    def __init__(self, array: np.ndarray, rows: np.ndarray):
        self._array, self._rows = array, rows

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index):
        return self._array[np.sort(self._rows[index])]


class _BatchDataset(Dataset):
    """Returns a whole batch per index list, so no per-sample collation is needed."""

    def __init__(self, split: SplitArrays):
        self.split = split

    def __len__(self) -> int:
        return len(self.split)

    def __getitem__(self, batch_index: list[int]):
        index = np.sort(np.asarray(batch_index))
        images = torch.from_numpy(np.ascontiguousarray(self.split.images[index]))
        labels = torch.from_numpy(self.split.labels[index])
        return images, labels, torch.from_numpy(index)


def make_loader(
    split: SplitArrays,
    batch_size: int,
    shuffle: bool,
    seed: int = 0,
    drop_last: bool = False,
) -> DataLoader:
    """A DataLoader that yields (uint8 images [B, 96, 96, 3], labels, positions).

    Batches are assembled by indexing the in-memory array, which is far faster
    than per-sample loading for 96x96 patches. Shuffling is done by a seeded
    RandomSampler. No worker processes are used: the work per batch is a single
    array gather, and augmentation runs on the GPU.
    """
    if shuffle:
        generator = torch.Generator().manual_seed(seed)
        sampler = RandomSampler(split, generator=generator)
    else:
        sampler = SequentialSampler(split)
    batches = BatchSampler(sampler, batch_size=batch_size, drop_last=drop_last)
    return DataLoader(
        _BatchDataset(split),
        sampler=batches,
        batch_size=None,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
