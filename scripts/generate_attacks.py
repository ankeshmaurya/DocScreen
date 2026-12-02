"""Generate forged images and masks from genuine manifest records."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from docscreen.data.attacks import (
    generate_copy_move,
    generate_photo_replace,
    generate_splice,
    generate_text_replace,
)
from docscreen.data.loaders import _read_image
from docscreen.data.manifest import ManifestRecord, read_manifest, write_manifest


def _write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)


def main() -> None:
    """Generate one deterministic attack per genuine manifest row."""
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest")
    parser.add_argument("output_dir")
    parser.add_argument("output_manifest")
    parser.add_argument(
        "--attack",
        choices=("text_replace", "photo_replace", "copy_move", "splice"),
        default="text_replace",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    forged_records: list[ManifestRecord] = []
    genuine_records = [
        record for record in read_manifest(args.manifest) if record.label == "genuine"
    ]
    for index, record in enumerate(genuine_records):
        image = _read_image(Path(record.path))
        height, width = image.shape[:2]
        box = (width // 4, height // 4, max(2, width // 4), max(2, height // 4))
        if args.attack == "text_replace":
            forged, mask = generate_text_replace(image, [box], seed=args.seed + index)
        elif args.attack == "photo_replace":
            replacement = np.roll(image, width // 3, axis=1)
            forged, mask = generate_photo_replace(image, box, replacement)
        elif args.attack == "copy_move":
            destination = (
                min(width - box[2], box[0] + width // 4),
                min(height - box[3], box[1] + height // 4),
            )
            forged, mask = generate_copy_move(image, box, destination)
        else:
            forged, mask = generate_splice(image, np.flip(image, axis=1), box)
        stem = f"{Path(record.path).stem}__{args.attack}"
        image_path = output_dir / f"{stem}.png"
        mask_path = output_dir / "masks" / f"{stem}.png"
        _write_image(image_path, forged)
        _write_image(mask_path, mask * 255)
        forged_records.append(
            ManifestRecord(
                str(image_path),
                record.doc_type,
                "forged",
                args.attack,
                "synthetic",
                str(mask_path),
                record.split,
                record.group_id,
            )
        )
    write_manifest(forged_records, args.output_manifest)


if __name__ == "__main__":
    main()
