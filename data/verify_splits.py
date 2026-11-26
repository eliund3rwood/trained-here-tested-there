"""Verify the packed dataset against the published split and check for leakage.

Writes results/tables/T1_splits.csv and prints:
    - split sizes next to the counts published in the WILDS paper,
    - per-hospital patch, slide and patient counts,
    - whether any slide, patient or hospital is shared between the training
      hospitals, the validation hospital and the test hospital,
    - how close in-distribution validation patches lie to training patches.

Usage:
    python data/verify_splits.py

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hospitalshift.data import Camelyon17, split_table  # noqa: E402
from hospitalshift.utils import PROJECT_ROOT  # noqa: E402


def main() -> int:
    dataset = Camelyon17()
    meta = dataset.meta
    ok = True

    table = split_table(meta)
    print("Split sizes\n" + table.to_string(index=False))
    ok &= bool(table["matches"].all())

    per_hospital = (
        meta.groupby("center")
        .agg(patches=("tumor", "size"), slides=("slide", "nunique"), patients=("patient", "nunique"),
             tumor_frac=("tumor", "mean"), split=("split", lambda s: "/".join(sorted(set(s)))))
        .reset_index()
        .rename(columns={"center": "hospital"})
    )
    print("\nPer hospital\n" + per_hospital.round(4).to_string(index=False))

    groups = {
        "training hospitals": meta[meta["split"].isin(["train", "id_val"])],
        "validation hospital": meta[meta["split"] == "val"],
        "test hospital": meta[meta["split"] == "test"],
    }
    patient_key = meta["center"].astype(str) + "_" + meta["patient"]
    print("\nLeakage between hospital groups (shared identifiers)")
    names = list(groups)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            shared_slides = set(groups[a]["slide"]) & set(groups[b]["slide"])
            shared_patients = set(patient_key[groups[a].index]) & set(patient_key[groups[b].index])
            print(f"  {a} vs {b}: slides {len(shared_slides)}, patients {len(shared_patients)}")
            ok &= not shared_slides and not shared_patients

    duplicates = int(meta.duplicated(["patient", "node", "x_coord", "y_coord"]).sum())
    print(f"\nDuplicate patch coordinates: {duplicates}")
    ok &= duplicates == 0

    # In-distribution validation is drawn from the training slides, so it is not independent.
    train, id_val = meta[meta["split"] == "train"], meta[meta["split"] == "id_val"]
    shared = set(train["slide"]) & set(id_val["slide"])
    near = 0
    for slide in shared:
        t = train.loc[train["slide"] == slide, ["x_coord", "y_coord"]].to_numpy()
        v = id_val.loc[id_val["slide"] == slide, ["x_coord", "y_coord"]].to_numpy()
        occupied = {(int(x), int(y)) for x, y in t}
        for x, y in v:
            near += any(
                (int(x) + dx, int(y) + dy) in occupied for dx in (-64, -32, 0, 32, 64) for dy in (-64, -32, 0, 32, 64)
            )
    print(
        f"In-distribution validation shares {len(shared)} of {id_val['slide'].nunique()} slides with training; "
        f"{near:,} of {len(id_val):,} of its patches ({100 * near / len(id_val):.1f}%) overlap a training patch. "
        "It is therefore reported only as an optimistic reference."
    )

    out = PROJECT_ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "T1_splits.csv", index=False)
    per_hospital.round(4).to_csv(out / "T1_hospitals.csv", index=False)
    print(f"\nWrote {out / 'T1_splits.csv'} and T1_hospitals.csv")
    print("VERIFICATION", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
