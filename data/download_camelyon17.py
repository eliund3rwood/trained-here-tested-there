"""Download the Camelyon17-WILDS v1.0 archive and verify its checksum.

The archive is fetched from the Hugging Face mirror that the official WILDS
code uses (https://github.com/p-lambda/wilds). The download resumes if it is
interrupted, and the SHA256 digest is checked against the value published in
the mirror's SHA256SUMS file.

Usage:
    python data/download_camelyon17.py [--out data/raw]

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = (
    "https://huggingface.co/datasets/pangwei/wilds-camelyon17/resolve/"
    "2ed40cf44d4e63de0e89f756e5ef95108127c1df/camelyon17_v1.0.tar.gz"
)
FILENAME = "camelyon17_v1.0.tar.gz"
EXPECTED_BYTES = 10_658_894_493
EXPECTED_SHA256 = "9895fa1f425cf4bc3454ca48dc18bd0a861c893d22df2b80cbd0d0e6d9cfe0b0"

CHUNK = 4 * 1024 * 1024
MAX_ATTEMPTS = 20


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, dest: Path) -> None:
    """Stream `url` into `dest`, resuming from the bytes already on disk."""
    part = dest.with_suffix(dest.suffix + ".part")
    last_report = time.time()

    for attempt in range(1, MAX_ATTEMPTS + 1):
        have = part.stat().st_size if part.exists() else 0
        if have >= EXPECTED_BYTES:
            break
        request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
        if have:
            request.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                if have and response.status != 206:
                    # The server ignored the range request, so start again.
                    have = 0
                mode = "ab" if have else "wb"
                with part.open(mode) as handle:
                    while block := response.read(CHUNK):
                        handle.write(block)
                        have += len(block)
                        if time.time() - last_report > 30:
                            pct = 100 * have / EXPECTED_BYTES
                            print(f"  {have / 1e9:6.2f} GB  ({pct:5.1f}%)", flush=True)
                            last_report = time.time()
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as error:
            print(f"  attempt {attempt} interrupted: {error}; retrying", flush=True)
            time.sleep(min(60, 5 * attempt))

    size = part.stat().st_size if part.exists() else 0
    if size != EXPECTED_BYTES:
        raise RuntimeError(f"Download incomplete: {size} of {EXPECTED_BYTES} bytes")
    part.replace(dest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / FILENAME

    if not dest.exists():
        print(f"Downloading {FILENAME} ({EXPECTED_BYTES / 1e9:.2f} GB) to {dest}")
        fetch(URL, dest)
    else:
        print(f"{dest} already exists; skipping download")

    print("Verifying SHA256 ...", flush=True)
    actual = sha256_of(dest)
    if actual != EXPECTED_SHA256:
        print(f"CHECKSUM MISMATCH\n  expected {EXPECTED_SHA256}\n  actual   {actual}")
        return 1
    print(f"OK  sha256={actual}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
