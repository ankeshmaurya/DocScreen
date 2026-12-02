"""Evidence module for QR, MRZ, and OCR consistency."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from docscreen.codes.consistency import compare_code_fields
from docscreen.codes.mrz import parse_mrz
from docscreen.codes.qr import QRData, decode_qr
from docscreen.core.base import EvidenceModule, timed
from docscreen.core.schemas import ModuleResult, Region


class CodesModule(EvidenceModule):
    """Decode machine-readable data and compare it with OCR fields."""

    name = "codes"

    @timed
    def run(self, image: np.ndarray, context: Mapping[str, Any]) -> ModuleResult:
        """Return check-digit failures and cross-source field mismatches."""
        qr = context.get("qr_data") or decode_qr(image)
        mrz = context.get("mrz_data")
        if mrz is None:
            mrz_text = context.get("mrz_text")
            ocr_result = context.get("ocr_result")
            if not mrz_text and ocr_result is not None:
                mrz_text = getattr(ocr_result, "text", "")
            mrz = parse_mrz(mrz_text) if mrz_text else None
            if mrz is None and ocr_result is not None:
                detections = getattr(ocr_result, "detections", ())
                lines = [str(item.text) for item in detections if getattr(item, "text", "").strip()]
                mrz = parse_mrz(lines) if lines else None
        if qr is None and mrz is None:
            code_present = bool(context.get("code_present", False))
            code_valid = context.get("code_valid")
            if code_present:
                if code_valid is False:
                    return ModuleResult(
                        self.name,
                        0.9,
                        0.95,
                        reasons=["machine-readable code failed validation"],
                        details={"qr_attempted": True, "mrz_attempted": True},
                    )
                if code_valid is True:
                    return ModuleResult(
                        self.name,
                        0.02,
                        0.95,
                        reasons=["machine-readable code validated"],
                        details={"qr_attempted": True, "mrz_attempted": True},
                    )
                return ModuleResult(
                    self.name,
                    0.1,
                    0.35,
                    reasons=["machine-readable code was present but not verified"],
                    details={"qr_attempted": True, "mrz_attempted": True},
                )
            return ModuleResult(
                self.name,
                None,
                0.0,
                available=False,
                reasons=["QR/MRZ decoding was attempted but no code was detected"],
                details={
                    "qr_attempted": True,
                    "mrz_attempted": True,
                    "mrz_status": (
                        "not_applicable"
                        if context.get("document_type") in {"aadhaar", "pan", "driving_licence"}
                        else "not_run"
                    ),
                },
            )
        reasons: list[str] = []
        regions: list[Region] = []
        machine = qr or mrz
        if mrz is not None and not mrz.valid:
            reasons.extend(
                f"{field.replace('_', ' ')} check digit failed"
                for field, valid in mrz.checks.items()
                if not valid
            )
        ocr_fields = context.get("ocr_fields") or context.get("fields")
        if ocr_fields is not None:
            reasons.extend(compare_code_fields(machine, ocr_fields))
        box = getattr(machine, "box", None)
        if box is None and qr is not None:
            box = getattr(qr, "box", None)
        if box is not None:
            x, y, w, h = box
            regions.append(Region(x, y, w, h, min(1.0, len(reasons) / 3), "machine-readable data"))
        score = min(1.0, len(reasons) / 3)
        confidence = 0.95 if mrz is not None or isinstance(qr, QRData) else 0.7
        details = {
            "qr": qr,
            "mrz": mrz,
            "mismatches": reasons,
            "qr_attempted": True,
            "mrz_attempted": True,
            "mrz_status": (
                "ran"
                if mrz is not None
                else (
                    "not_applicable"
                    if context.get("document_type") in {"aadhaar", "pan", "driving_licence"}
                    else "not_run"
                )
            ),
        }
        return ModuleResult(
            self.name, score, confidence, reasons=reasons, regions=regions, details=details
        )


def assess_codes(image: np.ndarray, context: Mapping[str, Any] | None = None) -> ModuleResult:
    """Run machine-readable code evidence directly."""
    return CodesModule().run(image, context or {})
