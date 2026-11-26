"""Export a small set of example patches for the web app and the README.

Writes data/samples/*.png and data/samples/samples.json. Six tumor and six
normal patches are drawn at random (fixed seed) from each hospital. The test
hospital is included only after the protocol freeze has unlocked it. The
dataset is CC0, so these patches can be redistributed.

Usage:
    python data/make_samples.py

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hospitalshift.data import Camelyon17, is_test_unlocked  # noqa: E402

ROLES = {0: "training", 3: "training", 4: "training", 1: "unseen, validation", 2: "unseen, test"}
PER_CLASS = 6


def main() -> int:
    out = Path(__file__).resolve().parent / "samples"
    out.mkdir(exist_ok=True)
    for old in out.glob("*.png"):
        old.unlink()

    dataset = Camelyon17()
    meta = dataset.meta
    rng = np.random.default_rng(2026)
    hospitals = [0, 3, 4, 1] + ([2] if is_test_unlocked() else [])
    index = []
    for hospital in hospitals:
        for tumor, label in ((0, "normal"), (1, "tumor")):
            members = np.flatnonzero((meta["center"].to_numpy() == hospital) & (meta["tumor"].to_numpy() == tumor))
            for i, row in enumerate(np.sort(rng.choice(members, PER_CLASS, replace=False))):
                name = f"hospital{hospital}_{label}_{i}.png"
                Image.fromarray(np.asarray(dataset._patches[row])).save(out / name)
                index.append(
                    {
                        "file": name,
                        "hospital": hospital,
                        "role": ROLES[hospital],
                        "label": label,
                        "slide": int(meta["slide"].iloc[row]),
                        "dataset_row": int(row),
                    }
                )
    (out / "samples.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"Wrote {len(index)} patches from hospitals {hospitals} to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
