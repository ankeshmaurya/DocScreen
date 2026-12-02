"""Create deterministic demo documents from held-out synthetic seeds.

The documents are synthetic (no real identity data). The seeds are disjoint from the
training, validation and test seeds used by scripts/train_patch_forensics.py, so the
learned detector has never seen these documents.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
from PIL import Image

from docscreen.data.degrade import defocus_blur
from docscreen.data.synthetic_dataset import build_sample

logging.getLogger("docscreen").setLevel(logging.ERROR)

DEMO_SEED = 90001


def _save(path: Path, image: np.ndarray) -> None:
    Image.fromarray(np.asarray(image).astype(np.uint8)).save(path)


def create_samples(root: Path) -> Path:
    """Create the demo directory and return it."""
    output = root / "data" / "demo"
    output.mkdir(parents=True, exist_ok=True)
    pan_seed = DEMO_SEED + 1  # seed % 4 == 2 would be a passport; choose a PAN seed below
    while pan_seed % 4 != 1:
        pan_seed += 1
    genuine = build_sample(pan_seed, None)
    _save(output / "genuine.png", genuine.image)
    for offset, kind in enumerate(("aadhaar", "passport", "driving_licence")):
        seed = pan_seed + 100 + offset
        sample = build_sample(seed, None, doc_type=kind)
        _save(output / f"genuine_{kind}.png", sample.image)
    names = {
        "text_replace": "text_replaced",
        "photo_replace": "photo_replaced",
        "copy_move": "copy_move",
        "splice": "splice",
        "inpaint_classical": "inpaint_classical",
    }
    for attack, name in names.items():
        forged = build_sample(pan_seed, attack)
        _save(output / f"{name}.png", forged.image)
        _save(output / f"{name}_mask.png", forged.mask * 255)
    _save(output / "blurry_genuine.png", defocus_blur(genuine.image, severity=0.6))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).parents[1])
    args = parser.parse_args()
    print(f"Demo samples written to {create_samples(args.root)}")


if __name__ == "__main__":
    main()
