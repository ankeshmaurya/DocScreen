"""Download optional docscreen model weights into the gitignored weights directory."""

from __future__ import annotations

import argparse

from docscreen.models_hub.download import download_all
from docscreen.models_hub.registry import MODEL_REGISTRY


def main() -> None:
    """Download selected models or all registered models."""
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*", choices=tuple(MODEL_REGISTRY))
    parser.add_argument("--weights-dir", default="weights")
    args = parser.parse_args()
    download_all(args.models or None, weights_dir=args.weights_dir)


if __name__ == "__main__":
    main()
