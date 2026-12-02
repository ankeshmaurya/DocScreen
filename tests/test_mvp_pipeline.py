"""Tests for each deterministic MVP evidence module."""

import numpy as np
import pytest

from docscreen.codes import verify_code
from docscreen.core.screening import screen_document
from docscreen.explain import summarize
from docscreen.face import assess_face_consistency
from docscreen.forensics import analyze_forensics
from docscreen.layout import assess_layout
from docscreen.metadata import inspect_metadata
from docscreen.ocr import validate_text
from docscreen.preprocessing import normalize_image
from docscreen.presentation import assess_presentation_attack
from docscreen.quality import assess_quality


@pytest.fixture
def image() -> np.ndarray:
    return np.full((20, 40, 3), 128, dtype=np.uint8)


def test_preprocessing_normalizes_shape(image: np.ndarray) -> None:
    output = normalize_image(image, (8, 16))
    assert output.shape == (8, 16, 3)
    assert output.dtype == np.float32


def test_quality_returns_module_result(image: np.ndarray) -> None:
    assert assess_quality(image).module == "quality"


def test_ocr_validates_pan() -> None:
    assert validate_text("ABCDE1234F", "pan").risk < 0.1


def test_forensics_returns_module_result(image: np.ndarray) -> None:
    assert analyze_forensics(image).module == "forensics"


def test_layout_detects_portrait(image: np.ndarray) -> None:
    assert assess_layout(np.zeros((40, 20))).risk > 0


def test_code_rejects_invalid() -> None:
    assert verify_code(code_present=True, code_valid=False).risk > 0.8


def test_face_rejects_bad_similarity() -> None:
    assert assess_face_consistency(0.1).risk > 0.8


def test_metadata_detects_editor() -> None:
    assert inspect_metadata({"software": "Photoshop"}).risk > 0.7


def test_presentation_detects_screen() -> None:
    assert assess_presentation_attack(screen_capture=True, printed_document=False).risk > 0


def test_end_to_end_and_explanation(image: np.ndarray) -> None:
    result = screen_document(
        image,
        text="ABCDE1234F",
        document_type="pan",
        code_present=True,
        code_valid=True,
        face_similarity=0.95,
        metadata={"camera": "test"},
    )
    assert 0 <= result.risk <= 1
    assert "screening risk" in summarize(result)
