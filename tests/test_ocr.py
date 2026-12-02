"""OCR engine, extraction, and validator tests."""

from datetime import date

import numpy as np
import pytest

from docscreen.core.schemas import DocType
from docscreen.ocr import (
    OCRDetection,
    OCRModule,
    OCRResult,
    StaticOCREngine,
    classify_document_type,
    extract_fields,
    validate_aadhaar,
    validate_dates,
    validate_driving_licence,
    validate_pan,
    validate_passport,
    verhoeff_check,
)
from docscreen.ocr.engine import PaddleOCREngine, create_ocr_engine


def _valid_aadhaar_prefix(prefix: str = "23456789012") -> str:
    for digit in "0123456789":
        candidate = prefix + digit
        if verhoeff_check(candidate):
            return candidate
    raise AssertionError("no checksum digit found")


def test_aadhaar_valid_and_invalid_cases() -> None:
    valid = _valid_aadhaar_prefix()
    assert validate_aadhaar(valid)[0]
    assert not validate_aadhaar("123456789012")[0]
    assert not validate_aadhaar(valid[:-1] + str((int(valid[-1]) + 1) % 10))[0]


@pytest.mark.parametrize("value", ["ABCCE1234F", "ABCFG1234L"])
def test_pan_valid_cases(value: str) -> None:
    assert validate_pan(value)[0]


def test_pan_holder_and_surname_rules() -> None:
    assert not validate_pan("ABCDA1234F")[0]
    assert not validate_pan("ABCDE1234F", "Kumar")[0]


@pytest.mark.parametrize("value", ["A1234567", "P7654321"])
def test_passport_valid_cases(value: str) -> None:
    assert validate_passport(value)[0]


def test_passport_invalid_case() -> None:
    assert not validate_passport("12345678")[0]


def test_driving_licence_cases() -> None:
    assert validate_driving_licence("DL-01-20201234567")[0]
    assert not validate_driving_licence("INVALID")[0]


def test_date_validity_and_cross_field_rules() -> None:
    errors = validate_dates("31/02/2001", today=date(2025, 1, 1))
    assert "date of birth is invalid" in errors
    errors = validate_dates("01/01/2030", today=date(2025, 1, 1))
    assert "date of birth cannot be in the future" in errors
    errors = validate_dates("01/01/2000", "01/01/2020", age=20, yob="2001", today=date(2025, 1, 1))
    assert "document expiry date is in the past" in errors
    assert "year of birth is inconsistent with date of birth" in errors


def test_doctype_and_spatial_field_extraction() -> None:
    detections = (OCRDetection("PAN ABCDE1234F", 0.9, ((10, 20), (110, 20), (110, 40), (10, 40))),)
    fields = extract_fields("INCOME TAX PAN ABCDE1234F NAME: KUMAR", DocType.PAN, detections)
    assert fields.document_number == "ABCDE1234F"
    assert fields.regions["document_number"].x == 10
    assert classify_document_type("REPUBLIC OF INDIA PASSPORT") == DocType.PASSPORT


def test_ocr_module_returns_rule_reasons_and_confidence() -> None:
    engine = StaticOCREngine(OCRResult("PAN ABCDE1234F", 0.88, ()))
    result = OCRModule(engine).run(np.zeros((10, 10, 3), dtype=np.uint8), {})
    assert result.confidence == 0.88
    assert result.details["document_type"] == "pan"
    assert result.available


def test_empty_ocr_is_available_but_suspicious() -> None:
    engine = StaticOCREngine(OCRResult("", 0.0, ()))
    result = OCRModule(engine).run(np.zeros((10, 10, 3), dtype=np.uint8), {})
    assert result.score > 0
    assert result.reasons


def test_paddleocr_strict_mode_rejects_incomplete_local_model(tmp_path) -> None:
    model_dir = tmp_path / "det"
    model_dir.mkdir()
    engine = PaddleOCREngine(
        detection_model_dir=str(model_dir),
        recognition_model_dir=str(model_dir),
        fallback_to_easyocr=False,
    )

    with pytest.raises(RuntimeError, match="local PaddleOCR model directory is incomplete"):
        engine.read(np.zeros((8, 8, 3), dtype=np.uint8))


def test_paddleocr_configuration_requires_local_model_paths() -> None:
    with pytest.raises(ValueError, match="automatic downloads are disabled"):
        create_ocr_engine(
            {
                "ocr": {"engine": "paddleocr"},
                "models": {"enabled": {"paddleocr": False}},
            }
        )
