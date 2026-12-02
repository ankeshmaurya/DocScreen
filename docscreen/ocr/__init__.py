"""OCR, field extraction, and validation."""

from docscreen.ocr.baseline import run_ocr_rules_baseline
from docscreen.ocr.doctype import classify_document_type
from docscreen.ocr.engine import (
    EasyOCREngine,
    OCRDetection,
    OCREngine,
    OCRResult,
    PaddleOCREngine,
    StaticOCREngine,
    create_ocr_engine,
)
from docscreen.ocr.fields import ExtractedFields, extract_fields
from docscreen.ocr.module import OCRModule, assess_ocr
from docscreen.ocr.validation import validate_text
from docscreen.ocr.validators import (
    parse_date,
    validate_aadhaar,
    validate_dates,
    validate_driving_licence,
    validate_fields,
    validate_pan,
    validate_passport,
    verhoeff_check,
)

__all__ = [
    "EasyOCREngine",
    "OCRDetection",
    "OCREngine",
    "OCRModule",
    "OCRResult",
    "PaddleOCREngine",
    "StaticOCREngine",
    "ExtractedFields",
    "assess_ocr",
    "classify_document_type",
    "create_ocr_engine",
    "extract_fields",
    "parse_date",
    "run_ocr_rules_baseline",
    "validate_aadhaar",
    "validate_dates",
    "validate_driving_licence",
    "validate_fields",
    "validate_pan",
    "validate_passport",
    "validate_text",
    "verhoeff_check",
]
