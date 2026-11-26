"""Launch the web application.

Usage:
    python app.py              # opens http://127.0.0.1:7860
    python app.py --cpu        # force CPU inference

Model weights must be present first:
    python models/download_checkpoints.py

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import argparse

from hospitalshift.serving.predictor import Predictor
from hospitalshift.serving.ui import build_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Trained Here, Tested There: demo application")
    parser.add_argument("--cpu", action="store_true", help="run inference on the CPU")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    predictor = Predictor(device="cpu" if args.cpu else None)
    print(f"Loaded {len(predictor.models)} models on {predictor.device}")
    build_app(predictor).launch(server_name="127.0.0.1", server_port=args.port)


if __name__ == "__main__":
    main()
