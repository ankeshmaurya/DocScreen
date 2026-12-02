"""Calibrate quality thresholds against genuine capture degradations."""

import argparse
from pathlib import Path

import numpy as np
import yaml

from docscreen.data.degrade import (
    defocus_blur,
    glare,
    photocopy,
    printed_rephotographed,
    screen_capture,
)
from docscreen.data.loaders import _read_image
from docscreen.data.manifest import read_manifest
from docscreen.quality.metrics import (
    blur_score,
    glare_score,
    low_resolution_score,
    photocopy_score,
    screen_recapture_score,
)


def main() -> None:
    """Estimate conservative quality thresholds and update a YAML file."""
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    genuine = [record for record in read_manifest(args.manifest) if record.label == "genuine"]
    samples = []
    for record in genuine:
        image = _read_image(Path(record.path))
        samples.extend(
            [
                image,
                defocus_blur(image, 0.5),
                glare(image, 0.5),
                photocopy(image, 0.5, args.seed),
                screen_capture(image, 0.5),
                printed_rephotographed(image, 0.5, args.seed),
            ]
        )
    if not samples:
        raise ValueError("manifest contains no genuine records")
    metrics = np.array(
        [
            [
                blur_score(image),
                glare_score(image),
                low_resolution_score(image),
                photocopy_score(image),
                screen_recapture_score(image),
            ]
            for image in samples
        ]
    )
    quality_scores = metrics.mean(axis=1)
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    config["quality"] = {
        "minimum_resolution": int(config.get("quality", {}).get("minimum_resolution", 400)),
        "recapture_score": float(np.quantile(quality_scores, 0.75)),
        "blur_score": float(np.quantile(metrics[:, 0], 0.75)),
        "glare_score": float(np.quantile(metrics[:, 1], 0.75)),
        "low_resolution_score": float(np.quantile(metrics[:, 2], 0.75)),
        "photocopy_score": float(np.quantile(metrics[:, 3], 0.75)),
        "screen_recapture_score": float(np.quantile(metrics[:, 4], 0.75)),
    }
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


if __name__ == "__main__":
    main()
