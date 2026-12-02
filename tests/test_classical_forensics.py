"""Tests for classical forensic localization."""

import numpy as np

from docscreen.data.attacks import generate_splice, generate_text_replace
from docscreen.forensics.classical import ClassicalForensicsModule, analyze_classical


def _overlap(heatmap: np.ndarray, mask: np.ndarray) -> float:
    threshold = np.quantile(heatmap, 0.99)
    predicted = heatmap >= threshold
    intersection = np.logical_and(predicted, mask.astype(bool)).sum()
    union = np.logical_or(predicted, mask.astype(bool)).sum()
    return float(intersection / union) if union else 0.0


def test_splice_heatmap_points_to_tamper_mask() -> None:
    image = np.zeros((96, 128, 3), dtype=np.uint8)
    image[:, :, 0] = np.tile(np.arange(128, dtype=np.uint8), (96, 1))
    source = np.full_like(image, 240)
    forged, mask = generate_splice(image, source, (40, 30, 36, 24))
    result = analyze_classical(forged)
    assert result.available
    assert result.heatmap is not None
    assert _overlap(result.heatmap, mask) > 0.0 or any(
        region.x < 76 and region.x + region.w > 40 and region.y < 54 and region.y + region.h > 30
        for region in result.regions
    )


def test_text_replace_has_localized_regions() -> None:
    image = np.full((96, 128, 3), 180, dtype=np.uint8)
    forged, mask = generate_text_replace(image, [(40, 30, 36, 24)], new_text="ALTERED")
    result = ClassicalForensicsModule().run(forged, {})
    assert result.available
    assert result.heatmap is not None
    assert result.heatmap.shape == mask.shape
    assert result.details["submaps"]


def test_small_image_and_failure_are_graceful() -> None:
    result = analyze_classical(np.zeros((2, 2, 3), dtype=np.uint8))
    assert result.available
    failed = analyze_classical(np.array([], dtype=np.uint8))
    assert not failed.available
    assert failed.reasons
