"""Framework-independent API service logic and response mapping."""

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import cv2
import numpy as np

from docscreen.api.models import (
    FieldCheckResponse,
    FieldResponse,
    ImageInfo,
    LayerResponse,
    ModuleResponse,
    QualityResponse,
    ReasonResponse,
    RegionResponse,
    ScreeningResponse,
    ThresholdsResponse,
)
from docscreen.core.schemas import ModuleResult, ScreeningResult
from docscreen.core.config import load_config
from docscreen.core.screening import calibrated_thresholds, screen_document
from docscreen.explain.heatmap import render_overlay
from docscreen.ocr.engine import OCREngine, create_ocr_engine
from docscreen.preprocessing.pipeline import perspective_correct

_DOCUMENT_TYPES = {"unknown", "aadhaar", "pan", "passport", "driving_licence"}


def screen_payload(
    payload: Mapping[str, Any],
    *,
    reference_selfie: np.ndarray | None = None,
) -> dict[str, Any]:
    """Validate a JSON-compatible payload and return a serializable screening result."""
    if "image" not in payload:
        raise ValueError("image is required")
    image = np.asarray(payload["image"])
    if image.ndim not in (2, 3) or image.size == 0:
        raise ValueError("image must be a non-empty 2D or 3D array")
    document_type = payload.get("document_type", "unknown")
    if document_type not in _DOCUMENT_TYPES:
        raise ValueError(f"unsupported document_type: {document_type}")
    corrected, _ = perspective_correct(image)
    config = load_config()
    ocr_engine = create_ocr_engine(config)
    result = screen_document(
        corrected,
        text=payload.get("text"),
        document_type=document_type,
        metadata=payload.get("metadata"),
        code_present=bool(payload.get("code_present", False)),
        code_valid=payload.get("code_valid"),
        face_similarity=payload.get("face_similarity"),
        screen_capture=bool(payload.get("screen_capture", False)),
        printed_document=bool(payload.get("printed_document", False)),
        ocr_engine=ocr_engine,
        reference_selfie=reference_selfie,
        quality_image=image,
    )
    overlay = render_overlay(corrected, result.module_results).image
    return {
        "risk": result.risk_score,
        "risk_score": result.risk_score,
        "confidence": result.confidence,
        "evidence_coverage": result.evidence_coverage,
        "verdict": result.verdict.value,
        "doc_type": result.doc_type.value,
        "heatmap": result.heatmap,
        "overlay": overlay,
        "reasons": list(result.reasons),
        "modules": [
            {
                "module": item.module,
                "risk": item.risk,
                "confidence": item.confidence,
                "status": item.evidence_status.value,
                "available": item.available,
                "reasons": list(item.reasons),
                "metadata": item.metadata,
            }
            for item in result.module_results
        ],
        "disclaimer": "This assists human review and is not legal proof.",
    }


def run_screening(
    image: np.ndarray,
    *,
    document_type: str,
    reference_selfie: np.ndarray | None = None,
    quality_image: np.ndarray | None = None,
    progress_callback: Any | None = None,
    enabled_modules: set[str] | None = None,
    ocr_engine: OCREngine | None = None,
) -> ScreeningResult:
    """Run the existing CPU pipeline with optional progress notifications."""
    config = load_config()
    return screen_document(
        image,
        document_type=document_type,
        reference_selfie=reference_selfie,
        enabled_modules=enabled_modules,
        progress_callback=progress_callback,
        ocr_engine=ocr_engine or create_ocr_engine(config),
        quality_image=quality_image,
    )


def prepare_screening_image(image: np.ndarray) -> np.ndarray:
    """Perspective-correct the upload before evidence extraction."""
    corrected, _ = perspective_correct(image)
    return corrected


def _label(name: str) -> str:
    return {
        "ocr": "OCR and field validation",
        "forensics": "Classical image forensics",
        "face": "Face consistency",
        "quality": "Image quality",
        "layout": "Document layout",
        "codes": "QR and MRZ verification",
        "metadata": "Metadata inspection",
        "presentation": "Presentation attack detection",
    }.get(name, name.replace("_", " ").title())


def _normal_region(result: ModuleResult, region: Any, shape: tuple[int, int]) -> RegionResponse:
    height, width = shape
    x, y, w, h = (float(region.x), float(region.y), float(region.w), float(region.h))
    if max(x, y, w, h) > 1:
        x, y, w, h = x / width, y / height, w / width, h / height
    return RegionResponse(
        id=0,
        x=max(0.0, min(1.0, x)),
        y=max(0.0, min(1.0, y)),
        w=max(0.0, min(1.0, w)),
        h=max(0.0, min(1.0, h)),
        label=str(region.label),
        module=result.name,
        score=float(np.clip(region.score, 0, 1)),
    )


def _transparent_layer(heatmap: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    if heatmap is None:
        values = np.zeros((height, width), dtype=np.float32)
    else:
        values = np.asarray(heatmap, dtype=np.float32)
        values = np.squeeze(values)
        values = cv2.resize(values, (width, height), interpolation=cv2.INTER_LINEAR)
    values = np.clip(values, 0, 1)
    colour = cv2.applyColorMap((values * 255).astype(np.uint8), cv2.COLORMAP_JET)
    colour = cv2.cvtColor(colour, cv2.COLOR_BGR2BGRA)
    colour[:, :, 3] = (values * 190).astype(np.uint8)
    return colour


def _masked(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    text = str(value)
    if field_name != "document_number" or len(text) <= 4:
        return text
    return "*" * (len(text) - 4) + text[-4:]


_FIELD_NAMES = ("name", "father_name", "dob", "yob", "gender", "document_number", "expiry", "address", "age")


def _fields(report: ScreeningResult) -> list[FieldResponse]:
    """Per-field status: each field is judged only by the rules that apply to it."""
    ocr = next((item for item in report.module_results if item.name == "ocr"), None)
    ocr_ran = bool(ocr and ocr.available and ocr.score is not None)
    raw = ocr.details.get("fields", {}) if ocr else {}
    raw = raw if isinstance(raw, Mapping) else {}
    rule_rows = ocr.details.get("field_checks", {}) if ocr else {}
    rule_rows = rule_rows if isinstance(rule_rows, Mapping) else {}
    fields = []
    for name in _FIELD_NAMES:
        value = raw.get(name)
        present = value is not None and value != ""
        checks: list[FieldCheckResponse] = []
        if present:
            rows = rule_rows.get(name, [])
            hard_failed = any(not row["passed"] and not row.get("soft") for row in rows)
            soft_failed = any(not row["passed"] and row.get("soft") for row in rows)
            status = "failed" if hard_failed else "warning" if soft_failed else "ok"
            checks.append(
                FieldCheckResponse(rule="Read from the document", passed=True, detail="Compare with the image")
            )
            checks.extend(
                FieldCheckResponse(rule=str(row["rule"]), passed=bool(row["passed"]), detail=str(row["detail"]))
                for row in rows
            )
        else:
            status = "unchecked"
            detail = (
                "Not found in the text OCR read from this image. The image may be too small or blurry, "
                "or this document type prints the field differently."
                if ocr_ran
                else "OCR did not run, so this field was not read."
            )
            checks.append(FieldCheckResponse(rule="Read from the document", passed=False, detail=detail))
        fields.append(
            FieldResponse(
                name=name,
                value=str(value) if present else None,
                masked_value=_masked(value, name) if present else None,
                status=status,
                checks=checks,
            )
        )
    return fields


# Only metrics that can trigger a retake are explained to the user. Photocopy and
# screen-recapture heuristics are experimental and never produce advice on their own.
_RETAKE_LIMITS = {"blur": 0.8, "glare": 0.15, "low_resolution": 0.5}


def _recapture_advice(quality: Mapping[str, Any], image_shape: tuple[int, int]) -> list[str]:
    height, width = image_shape
    advice = []
    if float(quality.get("blur", 0.0)) >= _RETAKE_LIMITS["blur"]:
        advice.append("The image is blurry: hold the camera steady and refocus before capturing the document.")
    if float(quality.get("glare", 0.0)) >= _RETAKE_LIMITS["glare"]:
        advice.append("Glare hides part of the document: tilt the card away from the light.")
    if float(quality.get("low_resolution", 0.0)) >= _RETAKE_LIMITS["low_resolution"]:
        advice.append(
            f"The image is only {width} x {height} pixels, too small to judge reliably. "
            "Use a photo at least 800 pixels wide with the whole card in frame."
        )
    return advice


def build_screening_response(
    report: ScreeningResult,
    *,
    image_shape: tuple[int, int],
    image_url: str,
    layer_urls: Mapping[str, str],
    identifier: str | None = None,
    created_at: datetime | None = None,
) -> ScreeningResponse:
    """Convert the existing report into the stable frontend response contract."""
    identifier = identifier or uuid4().hex
    created_at = created_at or datetime.now(UTC)
    region_values: list[RegionResponse] = []
    module_values: list[ModuleResponse] = []
    region_ids_by_module: dict[str, list[int]] = {}
    for result in report.module_results:
        ids = []
        for region in result.regions:
            converted = _normal_region(result, region, image_shape)
            converted = RegionResponse(
                id=len(region_values) + 1,
                x=converted.x,
                y=converted.y,
                w=converted.w,
                h=converted.h,
                label=converted.label,
                module=converted.module,
                score=converted.score,
            )
            region_values.append(converted)
            ids.append(converted.id)
        region_ids_by_module[result.name] = ids
        module_values.append(
            ModuleResponse(
                name=result.name,
                label=_label(result.name),
                available=result.available,
                status=result.evidence_status.value,
                unavailable_reason=None if result.available else (
                    result.reasons[0] if result.reasons else "module unavailable"
                ),
                score=result.score,
                confidence=result.confidence,
                reasons=list(result.reasons),
                region_ids=ids,
            )
        )
    reasons: list[ReasonResponse] = []
    for result in report.module_results:
        if result.score is None:
            continue
        severity = "high" if result.score >= 0.8 else "medium" if result.score >= 0.5 else "low"
        for text in result.reasons:
            reasons.append(
                ReasonResponse(
                    id=f"reason-{len(reasons) + 1}",
                    text=str(text),
                    severity=severity,
                    module=result.name,
                    region_ids=region_ids_by_module.get(result.name, []),
                )
            )
    quality_result = next((item for item in report.module_results if item.name == "quality"), None)
    quality = quality_result.details.get("quality_result", {}) if quality_result else {}
    quality = quality if isinstance(quality, Mapping) else {}
    advice = _recapture_advice(quality, image_shape)
    layers = [
        LayerResponse(module=name, label=_label(name), url=url)
        for name, url in layer_urls.items()
    ]
    return ScreeningResponse(
        id=identifier,
        created_at=created_at,
        verdict=report.verdict.value,
        risk_score=report.risk_score,
        confidence=report.confidence,
        evidence_coverage=report.evidence_coverage,
        risk_interval=(
            max(0.0, report.risk_score - 0.1),
            min(1.0, report.risk_score + 0.1),
        ),
        doc_type=report.doc_type.value,
        image=ImageInfo(width=image_shape[1], height=image_shape[0], url=image_url),
        quality=QualityResponse(
            blur=float(quality.get("blur", 0.0)),
            glare=float(quality.get("glare", 0.0)),
            resolution=float(quality.get("low_resolution", 0.0)),
            recapture_advice=advice,
        ),
        modules=module_values,
        reasons=reasons,
        regions=region_values,
        layers=layers,
        fields=_fields(report),
        timings_ms=dict(report.timings),
        thresholds=ThresholdsResponse(
            review=calibrated_thresholds().get("review_risk", 0.5),
            reject=calibrated_thresholds().get("reject_risk", 0.8),
        ),
    )
