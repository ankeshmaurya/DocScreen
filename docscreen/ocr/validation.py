"""Text and identity-field validation without requiring an OCR engine."""

import re

from docscreen.core.schemas import ModuleResult


def validate_text(text: str | None, document_type: str = "unknown") -> ModuleResult:
    """Validate common Indian identity-document patterns in OCR text."""
    if text is None:
        return ModuleResult(
            "ocr",
            None,
            0.0,
            available=False,
            reasons=("OCR was not run; no OCR text was supplied",),
        )
    value = text.upper()
    patterns = {
        "pan": r"\b[A-Z]{5}[0-9]{4}[A-Z]\b",
        "aadhaar": r"\b[2-9][0-9]{3}\s?[0-9]{4}\s?[0-9]{4}\b",
        "passport": r"\b[A-Z][0-9]{7}\b",
        "driving_licence": r"\b[A-Z]{2}[0-9]{2}\s?[0-9]{4,13}\b",
    }
    pattern = patterns.get(document_type)
    matched = bool(pattern and re.search(pattern, value))
    if not text.strip():
        return ModuleResult(
            "ocr",
            0.25,
            0.1,
            heatmap=[[0.25]],
            reasons=("OCR ran but did not detect readable text",),
        )
    if document_type != "unknown" and not matched:
        return ModuleResult(
            "ocr",
            0.65,
            0.8,
            heatmap=[[0.65]],
            reasons=(f"{document_type} identifier pattern not found",),
        )
    return ModuleResult(
        "ocr", 0.05, 0.85, heatmap=[[0.05]], reasons=("expected identity fields detected",)
    )
