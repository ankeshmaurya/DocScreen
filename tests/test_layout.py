"""Tests for genuine layout templates and shifted-layout detection."""

import numpy as np

from docscreen.layout import LayoutModule, build_template
from docscreen.ocr.engine import OCRDetection, OCRResult


def test_template_normalizes_genuine_boxes() -> None:
    template = build_template(
        [
            {
                "width": 1000,
                "height": 600,
                "doc_type": "pan",
                "photo": [700, 100, 180, 220],
                "qr_code": [50, 450, 100, 100],
            }
        ],
        doc_type="pan",
    )
    assert template["elements"]["photo"]["box"] == [0.7, 1 / 6, 0.18, 220 / 600]


def test_shifted_photo_is_reported() -> None:
    template = build_template(
        [{"width": 1000, "height": 600, "doc_type": "pan", "photo": [700, 100, 180, 220]}],
        doc_type="pan",
    )
    result = LayoutModule({"pan": template}).run(
        np.zeros((600, 1000, 3), dtype=np.uint8),
        {"doc_type": "pan", "face_box": [500, 100, 180, 220]},
    )
    assert result.available
    assert result.score > 0.15
    assert any("photo box is shifted" in reason for reason in result.reasons)
    assert result.regions


def test_text_spacing_and_unknown_type() -> None:
    template = build_template(
        [
            {
                "width": 1000,
                "height": 600,
                "doc_type": "pan",
                "text_boxes": [[100, 100, 200, 20], [100, 140, 200, 20]],
            }
        ],
        doc_type="pan",
    )
    detections = tuple(
        OCRDetection(
            text="FIELD",
            confidence=0.9,
            box=tuple((x, y) for x, y in [(100, 100), (300, 100), (300, 120), (100, 120)]),
        )
        for _ in range(2)
    )
    result = LayoutModule({"pan": template}).run(
        np.zeros((600, 1000, 3), dtype=np.uint8),
        {"doc_type": "pan", "ocr_result": OCRResult("FIELD FIELD", 0.9, detections)},
    )
    assert result.available
    unknown = LayoutModule({"pan": template}).run(
        np.zeros((600, 1000, 3), dtype=np.uint8), {"doc_type": "passport"}
    )
    assert not unknown.available
