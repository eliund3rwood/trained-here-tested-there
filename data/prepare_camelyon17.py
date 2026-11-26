"""Pack the Camelyon17-WILDS archive into one array file plus a metadata table.

The archive holds 455,954 small PNG files. Extracting them individually is slow
on Windows, so this script streams the tar file and writes every decoded patch
straight into a single uint8 array of shape [N, 96, 96, 3], in the row order of
the archive's metadata.csv. It also writes a metadata table that carries the
official WILDS split for each patch.

Outputs (in --out, default data/processed):
    patches_u8.npy   uint8 [455954, 96, 96, 3], RGB
    metadata.csv     patient, node, x_coord, y_coord, tumor, slide, center, split

Usage:
    python data/prepare_camelyon17.py [--archive data/raw/camelyon17_v1.0.tar.gz]

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import argparse
import io
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hospitalshift.data import (  # noqa: E402
    ARRAY_NAME,
    METADATA_NAME,
    PATCH_SIZE,
    assign_official_split,
    split_table,
)


def patch_path(patient: str, node: int, x: int, y: int) -> str:
    """Path of a patch inside the archive, as built by the WILDS loader."""
    stem = f"patient_{patient}_node_{node}"
    return f"patches/{stem}/patch_{stem}_x_{x}_y_{y}.png"


def read_metadata(archive: Path) -> pd.DataFrame:
    """Read metadata.csv from the archive stream (it is the first member)."""
    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tar:
            if member.name.lstrip("./") == "metadata.csv":
                handle = tar.extractfile(member)
                return pd.read_csv(handle, index_col=0, dtype={"patient": "str"})
    raise RuntimeError("metadata.csv not found in archive")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--archive", type=Path, default=Path("data/raw/camelyon17_v1.0.tar.gz"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    meta = read_metadata(args.archive).reset_index(drop=True)
    n = len(meta)
    print(f"metadata.csv: {n:,} rows, columns {list(meta.columns)}")

    row_of = {
        patch_path(p, nd, x, y): i
        for i, (p, nd, x, y) in enumerate(
            zip(meta["patient"], meta["node"], meta["x_coord"], meta["y_coord"])
        )
    }
    if len(row_of) != n:
        raise RuntimeError("metadata.csv contains duplicate patch coordinates")

    array_path = args.out / ARRAY_NAME
    patches = np.lib.format.open_memmap(
        array_path, mode="w+", dtype=np.uint8, shape=(n, PATCH_SIZE, PATCH_SIZE, 3)
    )
    filled = np.zeros(n, dtype=bool)

    start = time.time()
    with tarfile.open(args.archive, mode="r|gz") as tar:
        for member in tar:
            name = member.name.lstrip("./")
            if not name.endswith(".png"):
                continue
            row = row_of.get(name)
            if row is None:
                raise RuntimeError(f"Archive member not listed in metadata.csv: {name}")
            image = Image.open(io.BytesIO(tar.extractfile(member).read())).convert("RGB")
            if image.size != (PATCH_SIZE, PATCH_SIZE):
                raise RuntimeError(f"Unexpected patch size {image.size} for {name}")
            patches[row] = np.asarray(image)
            filled[row] = True
            done = int(filled.sum())
            if done % 25_000 == 0:
                rate = done / (time.time() - start)
                print(f"  {done:>7,} / {n:,} patches  ({rate:,.0f}/s)", flush=True)

    if not filled.all():
        raise RuntimeError(f"{int((~filled).sum())} patches listed in metadata.csv were not found")
    patches.flush()
    del patches

    meta["split"] = assign_official_split(meta)
    meta.to_csv(args.out / METADATA_NAME, index=False)

    print(f"Wrote {array_path} and {args.out / METADATA_NAME} in {time.time() - start:.0f}s\n")
    print(split_table(meta).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
