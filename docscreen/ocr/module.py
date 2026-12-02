"""OCR and rules evidence module."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from docscreen.core.base import EvidenceModule, timed
from docscreen.core.schemas import ModuleResult
from docscreen.ocr.doctype import classify_document_type
from docscreen.ocr.engine import OCREngine, OCRResult, create_ocr_engine
from docscreen.ocr.fields import extract_fields
from docscreen.ocr.prepare import rescale_result, upscale_for_ocr
from docscreen.ocr.validators import field_checks, is_soft_failure, validate_fields


class OCRModule(EvidenceModule):
    """Run OCR, field extraction, and document-specific validation."""

    name = "ocr"

    def __init__(
        self,
        engine: OCREngine | None = None,
        config: Mapping[str, Any] | object | None = None,
    ) -> None:
        self.engine = engine or create_ocr_engine(config)
        self.last_result: OCRResult | None = None

    def _read(self, image: np.ndarray) -> OCRResult:
        """Read text, enlarging small images first so characters are legible."""
        prepared, scale = upscale_for_ocr(image)
        return rescale_result(self.engine.read(prepared), scale)

    @timed
    def run(self, image: np.ndarray, context: Mapping[str, Any]) -> ModuleResult:
        """Return rule failures as suspiciousness evidence."""
        provided_result = context.get("ocr_result")
        ocr_result = (
            provided_result
            if isinstance(provided_result, OCRResult)
            else self._read(image)
        )
        self.last_result = ocr_result
        requested_type = str(context.get("document_type", "unknown"))
        doc_type = (
            requested_type
            if requested_type in {"aadhaar", "pan", "passport", "driving_licence"}
            else classify_document_type(ocr_result.text).value
        )
        doc_type = str(getattr(doc_type, "value", doc_type))
        fields = extract_fields(ocr_result.text, doc_type, ocr_result.detections)
        all_failures = validate_fields(fields)
        failures = [item for item in all_failures if not is_soft_failure(item)]
        soft_notes = [item for item in all_failures if is_soft_failure(item)]
        if not ocr_result.text.strip():
            failures.append("no OCR text was detected")
        score = min(1.0, len(failures) / 4)
        regions = [
            fields.regions[name]
            for name in fields.regions
            if name in {"document_number", "dob", "expiry"}
        ]
        reasons = [f"OCR validation failed: {failure}." for failure in failures]
        reasons += [f"Note: {note} (naming conventions vary, so this is not treated as a failure)." for note in soft_notes]
        return ModuleResult(
            self.name,
            score,
            ocr_result.confidence,
            reasons=reasons,
            regions=regions,
            details={
                "text": ocr_result.text,
                "document_type": doc_type,
                "fields": vars(fields),
                "field_checks": field_checks(fields),
                "ocr_confidence": ocr_result.confidence,
                "engine": type(self.engine).__name__,
            },
        )


def assess_ocr(image: np.ndarray, engine: OCREngine | None = None) -> ModuleResult:
    """Run OCR rules directly with an injectable engine."""
    return OCRModule(engine).run(image, {})
