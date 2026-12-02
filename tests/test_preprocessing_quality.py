"""Tests for preprocessing and quality routing."""

from pathlib import Path

import numpy as np
from PIL import Image

from docscreen.core.pipeline import fuse_results
from docscreen.core.schemas import Verdict
from docscreen.preprocessing import preprocess
from docscreen.quality import QualityModule


def test_preprocessing_preserves_original_and_falls_back() -> None:
    image = np.full((32, 48, 3), 120, dtype=np.uint8)
    result = preprocess(image, (24, 16))
    assert result.original.shape == image.shape
    assert result.working.shape == (16, 24, 3)
    assert not result.document_detected
    assert np.array_equal(image, result.original)


def test_exif_orientation_is_fixed(tmp_path: Path) -> None:
    image = Image.new("RGB", (4, 8), "white")
    image.save(tmp_path / "oriented.jpg", exif=Image.Exif())
    from docscreen.preprocessing import load_image

    assert load_image(tmp_path / "oriented.jpg").shape == (8, 4, 3)


def test_bad_genuine_capture_requires_recapture_not_forgery() -> None:
    image = np.full((32, 32, 3), 128, dtype=np.uint8)
    result = QualityModule().run(
        image,
        {"quality_thresholds": {"recapture_score": 0.1, "minimum_resolution": 400}},
    )
    report = fuse_results([result])
    assert result.details["recommendation"] == "RECAPTURE_NEEDED"
    assert report.verdict == Verdict.RECAPTURE_NEEDED
    assert report.verdict != Verdict.LIKELY_MANIPULATED


def test_quality_result_contains_all_metrics() -> None:
    image = np.random.default_rng(42).integers(0, 255, (128, 128, 3), dtype=np.uint8)
    result = QualityModule().run(image, {})
    details = result.details["quality_result"]
    assert {
        "blur",
        "glare",
        "low_resolution",
        "photocopy",
        "screen_recapture",
        "overall",
    } <= details.keys()
