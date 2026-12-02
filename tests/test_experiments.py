"""Smoke tests for deterministic experiment reporting."""

from pathlib import Path

import numpy as np
import yaml

from docscreen.data.manifest import ManifestRecord, write_manifest
from docscreen.experiments.runner import bootstrap_intervals, run_experiments


def test_bootstrap_intervals_are_reproducible() -> None:
    targets = np.asarray([False, True, False, True])
    probabilities = np.asarray([0.1, 0.9, 0.2, 0.8])
    assert bootstrap_intervals(targets, probabilities, seed=7, samples=20) == bootstrap_intervals(
        targets, probabilities, seed=7, samples=20
    )


def test_experiment_runner_writes_reproducible_artifacts(tmp_path: Path) -> None:
    records = []
    for index in range(4):
        image_path = tmp_path / f"image{index}.npy"
        image = np.full((32, 32, 3), 30 + index * 60, dtype=np.uint8)
        mask_path = tmp_path / f"mask{index}.npy"
        mask = np.zeros((32, 32), dtype=np.uint8)
        if index % 2:
            mask[8:16, 8:16] = 1
        np.save(image_path, image)
        np.save(mask_path, mask)
        records.append(
            ManifestRecord(
                str(image_path),
                "pan",
                "forged" if index % 2 else "genuine",
                "splice" if index % 2 else "none",
                "synthetic",
                str(mask_path),
                group_id=f"group{index}",
            )
        )
    manifest = tmp_path / "manifest.csv"
    write_manifest(records, manifest)
    config = tmp_path / "experiment.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "experiment_id": "smoke",
                "output_root": str(tmp_path / "results"),
                "seed": 11,
                "manifest": str(manifest),
                "bootstrap_samples": 5,
                "ablation_modules": ["ocr"],
                "protocols": ["random_stratified"],
                "baselines": {"image_size": 32, "epochs": 1, "batch_size": 1},
            }
        ),
        encoding="utf-8",
    )
    output = run_experiments(config)
    assert (output / "results.csv").exists()
    assert (output / "results.tex").exists()
    assert (output / "results.json").exists()
    assert (output / "summary.md").exists()
    assert (output / "reviewer_study.csv").exists()
