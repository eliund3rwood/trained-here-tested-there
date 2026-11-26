"""Download the trained model weights listed in models/checkpoints.json.

Files are saved to models/weights/ and verified against the SHA256 recorded in
the manifest. Files that are already present and valid are skipped.

Usage:
    python models/download_checkpoints.py

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = MODELS_DIR / "weights"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    manifest = json.loads((MODELS_DIR / "checkpoints.json").read_text(encoding="utf-8"))
    WEIGHTS_DIR.mkdir(exist_ok=True)
    failed = False
    for entry in manifest["models"]:
        target = WEIGHTS_DIR / entry["file"]
        if target.exists() and sha256_of(target) == entry["sha256"]:
            print(f"ok       {entry['file']}")
            continue
        if not entry["url"]:
            print(f"missing  {entry['file']} (no download URL recorded)")
            failed = True
            continue
        print(f"fetching {entry['file']} ({entry['bytes'] / 1e6:.0f} MB) ...", flush=True)
        request = urllib.request.Request(entry["url"], headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(request, timeout=120) as response, target.open("wb") as handle:
            while block := response.read(1 << 20):
                handle.write(block)
        if sha256_of(target) != entry["sha256"]:
            print(f"CHECKSUM MISMATCH for {entry['file']}")
            target.unlink()
            failed = True
        else:
            print(f"ok       {entry['file']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
