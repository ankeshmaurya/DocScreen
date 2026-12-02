"""Smoke tests for the four proposal comparison systems."""

from pathlib import Path

import numpy as np

from docscreen.baselines import (
    MobileNetClassifier,
    OCRRulesBaseline,
    ProposedBaseline,
    ResNetClassifier,
)
from docscreen.data.manifest import ManifestRecord


def test_all_baselines_fit_and_predict_on_tiny_fixture(tmp_path: Path) -> None:
    records = []
    for index in range(2):
        image = np.full((32, 32, 3), 40 + index * 180, dtype=np.uint8)
        path = tmp_path / f"image{index}.npy"
        np.save(path, image)
        records.append(
            ManifestRecord(
                str(path),
                "pan",
                "forged" if index else "genuine",
                "none",
                "synthetic",
                split="train",
                group_id=f"group{index}",
            )
        )
    for baseline in (
        ResNetClassifier(image_size=32, epochs=1, batch_size=1),
        MobileNetClassifier(image_size=32, epochs=1, batch_size=1),
        OCRRulesBaseline(),
        ProposedBaseline("pan"),
    ):
        baseline.fit(records)
        probabilities = baseline.predict_proba([record.path for record in records])
        assert probabilities.shape == (2,)
        assert np.all((probabilities >= 0) & (probabilities <= 1))
        assert baseline.model_size_mb >= 0
        assert baseline.inference_time_ms >= 0
