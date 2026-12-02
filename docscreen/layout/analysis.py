"""Template-backed document layout analysis."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from docscreen.core.base import EvidenceModule, timed
from docscreen.core.schemas import DocType, ModuleResult, Region
from docscreen.ocr.engine import OCRDetection, OCRResult

ELEMENTS = ("photo", "logo", "text_fields", "qr_code", "signature")


def _box(value: Any) -> tuple[float, float, float, float] | None:
    """Convert common box formats to x, y, width, height."""
    if isinstance(value, Mapping):
        keys = ("x", "y", "w", "h")
        if all(key in value for key in keys):
            return tuple(float(value[key]) for key in keys)  # type: ignore[return-value]
        if all(key in value for key in ("x1", "y1", "x2", "y2")):
            return (
                float(value["x1"]),
                float(value["y1"]),
                float(value["x2"]) - float(value["x1"]),
                float(value["y2"]) - float(value["y1"]),
            )
    if isinstance(value, Sequence) and len(value) == 4:
        return tuple(float(item) for item in value)  # type: ignore[return-value]
    return None


def normalize_box(box: Sequence[float], width: float, height: float) -> list[float]:
    """Normalize a pixel box to document width and height."""
    x, y, w, h = (float(item) for item in box)
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    return [x / width, y / height, w / width, h / height]


def _denormalize(box: Sequence[float], width: int, height: int) -> tuple[float, ...]:
    return (
        float(box[0]) * width,
        float(box[1]) * height,
        float(box[2]) * width,
        float(box[3]) * height,
    )


def _iou(first: Sequence[float], second: Sequence[float]) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0.0


def _centre_distance(first: Sequence[float], second: Sequence[float]) -> float:
    return float(
        np.hypot(
            (first[0] + first[2] / 2) - (second[0] + second[2] / 2),
            (first[1] + first[3] / 2) - (second[1] + second[3] / 2),
        )
    )


def _sample_elements(sample: Mapping[str, Any]) -> dict[str, list[float]]:
    source = sample.get("elements", sample)
    result: dict[str, list[float]] = {}
    for name in ELEMENTS:
        value = source.get(name) if isinstance(source, Mapping) else None
        parsed = _box(value)
        if parsed is not None:
            result[name] = list(parsed)
    return result


def build_template(
    samples: Iterable[Mapping[str, Any]],
    *,
    doc_type: str | DocType,
    image_size: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Build a normalized layout template from genuine element annotations."""
    samples = list(samples)
    normalized: dict[str, list[list[float]]] = {name: [] for name in ELEMENTS}
    for sample in samples:
        width, height = image_size or (
            int(sample.get("width", 0)),
            int(sample.get("height", 0)),
        )
        if width <= 0 or height <= 0:
            raise ValueError("each sample needs positive width and height")
        for name, value in _sample_elements(sample).items():
            if max(value) <= 1.0:
                normalized[name].append(value)
            else:
                normalized[name].append(normalize_box(value, width, height))
    elements: dict[str, dict[str, Any]] = {}
    for name, boxes in normalized.items():
        if not boxes:
            continue
        elements[name] = {
            "box": [float(np.median([box[index] for box in boxes])) for index in range(4)],
            "sample_count": len(boxes),
        }
    text_boxes: list[list[float]] = []
    for sample in samples:
        width, height = image_size or (
            int(sample.get("width", 0)),
            int(sample.get("height", 0)),
        )
        for box in _sample_text_boxes(sample):
            text_boxes.append(list(box) if max(box) <= 1.0 else normalize_box(box, width, height))
    if text_boxes:
        normalized_text = text_boxes
        heights = [box[3] for box in normalized_text]
        centres = sorted(box[1] + box[3] / 2 for box in normalized_text)
        gaps = [centres[index + 1] - centres[index] for index in range(len(centres) - 1)]
        elements["text_fields"] = {
            **elements.get("text_fields", {}),
            "box": elements.get("text_fields", {}).get(
                "box",
                [
                    0.0,
                    float(np.median([box[1] for box in normalized_text])),
                    1.0,
                    float(np.median(heights)),
                ],
            ),
            "font_height": float(np.median(heights)),
            "line_gaps": gaps,
            "alignment_centres": [box[0] + box[2] / 2 for box in normalized_text],
        }
    return {"doc_type": DocType(doc_type).value, "version": 1, "elements": elements}


def _sample_text_boxes(sample: Mapping[str, Any]) -> list[tuple[float, float, float, float]]:
    values = sample.get("text_boxes", sample.get("ocr_boxes", []))
    result = []
    for value in values if isinstance(values, Sequence) else []:
        parsed = _box(value.get("box") if isinstance(value, Mapping) else value)
        if parsed is not None:
            result.append(parsed)
    return result


def save_template(template: Mapping[str, Any], path: str | Path) -> None:
    """Write a layout template as readable JSON."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(template, indent=2, sort_keys=True), encoding="utf-8")


def load_template(path: str | Path) -> dict[str, Any]:
    """Load and validate a layout template."""
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("elements"), dict):
        raise ValueError("layout template must contain an elements object")
    return value


def _ocr_detections(context: Mapping[str, Any]) -> tuple[OCRDetection, ...]:
    value = context.get("ocr_result")
    if value is None:
        value = context.get("ocr_detections")
    if value is None:
        return ()
    if isinstance(value, OCRResult):
        return value.detections
    if isinstance(value, Mapping):
        value = value.get("detections", ()) or ()
    try:
        return tuple(item for item in value if isinstance(item, OCRDetection))
    except TypeError:
        return ()


def _detected_elements(
    context: Mapping[str, Any], width: int, height: int
) -> dict[str, list[float]]:
    result: dict[str, list[float]] = {}
    for name, keys in {
        "photo": ("face_box", "photo_box"),
        "logo": ("logo_box",),
        "qr_code": ("qr_box", "code_box"),
        "signature": ("signature_box",),
    }.items():
        for key in keys:
            parsed = _box(context.get(key))
            if parsed is not None:
                result[name] = (
                    normalize_box(parsed, width, height) if max(parsed) > 1 else list(parsed)
                )
                break
    detections = _ocr_detections(context)
    if detections:
        boxes = []
        for detection in detections:
            xs = [point[0] for point in detection.box]
            ys = [point[1] for point in detection.box]
            boxes.append(
                normalize_box(
                    (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)), width, height
                )
            )
        result["text_fields"] = [
            min(box[0] for box in boxes),
            min(box[1] for box in boxes),
            max(box[0] + box[2] for box in boxes) - min(box[0] for box in boxes),
            max(box[1] + box[3] for box in boxes) - min(box[1] for box in boxes),
        ]
        result["_text_boxes"] = boxes  # type: ignore[assignment]
    return result


class LayoutModule(EvidenceModule):
    """Compare detected document elements with a genuine layout template."""

    name = "layout"

    def __init__(self, templates: Mapping[str, Mapping[str, Any]] | str | Path) -> None:
        if isinstance(templates, (str, Path)):
            path = Path(templates)
            self.templates = (
                {file.stem: load_template(file) for file in path.glob("*.json")}
                if path.is_dir()
                else self._single_template(path)
            )
        else:
            self.templates = dict(templates)

    @staticmethod
    def _single_template(path: Path) -> dict[str, dict[str, Any]]:
        template = load_template(path)
        return {str(template["doc_type"]): template}

    @timed
    def run(self, image: np.ndarray, context: Mapping[str, Any]) -> ModuleResult:
        """Return element drift, font, alignment, and spacing evidence."""
        height, width = image.shape[:2]
        doc_type = context.get("doc_type", context.get("document_type", "other"))
        doc_type = getattr(doc_type, "value", str(doc_type)).lower()
        template = self.templates.get(doc_type)
        if template is None or doc_type in {"other", "unknown"}:
            return ModuleResult(
                self.name,
                0.0,
                0.0,
                available=False,
                reasons=["no layout template is available for this document type"],
            )
        expected = template.get("elements", {})
        detected = _detected_elements(context, width, height)
        reasons: list[str] = []
        regions: list[Region] = []
        drift_scores: list[float] = []
        for name, entry in expected.items():
            target = _box(entry.get("box") if isinstance(entry, Mapping) else entry)
            actual = _box(detected.get(name))
            if target is None:
                continue
            if actual is None:
                drift = 1.0
                reasons.append(f"{name.replace('_', ' ')} box is missing")
                actual = target
            else:
                iou = _iou(target, actual)
                distance = _centre_distance(target, actual)
                drift = min(1.0, 0.65 * (1.0 - iou) + 0.35 * min(1.0, distance / 0.25))
                if drift >= 0.15:
                    percent = round(distance * 100)
                    reasons.append(
                        f"{name.replace('_', ' ')} box is shifted {percent}% "
                        "from the expected position"
                    )
            drift_scores.append(drift)
            if drift >= 0.15:
                x, y, w, h = _denormalize(actual, width, height)
                regions.append(Region(x, y, w, h, drift, f"layout:{name}"))
        text_boxes = detected.get("_text_boxes", [])
        if isinstance(text_boxes, list) and isinstance(expected.get("text_fields"), Mapping):
            baseline = expected["text_fields"]
            heights = [box[3] for box in text_boxes]
            if (
                baseline.get("font_height")
                and abs(float(np.median(heights)) - baseline["font_height"])
                / baseline["font_height"]
                > 0.25
            ):
                drift_scores.append(0.6)
                reasons.append("text field font size is inconsistent with the template")
            centres = sorted(box[0] + box[2] / 2 for box in text_boxes)
            if len(centres) > 1 and baseline.get("line_gaps"):
                gaps = np.diff(sorted(box[1] + box[3] / 2 for box in text_boxes))
                expected_gap = float(np.median(baseline["line_gaps"]))
                if expected_gap and abs(float(np.median(gaps)) - expected_gap) / expected_gap > 0.3:
                    drift_scores.append(0.55)
                    reasons.append("spacing between text fields is not uniform")
                if float(np.std(centres)) > 0.12:
                    drift_scores.append(0.45)
                    reasons.append("text fields are not aligned consistently")
        score = float(np.mean(drift_scores)) if drift_scores else 0.0
        return ModuleResult(
            self.name,
            score,
            0.9 if detected else 0.35,
            reasons=reasons,
            regions=regions,
            details={
                "doc_type": doc_type,
                "template_version": template.get("version", 1),
                "detected_elements": detected,
            },
        )


def assess_layout(image: np.ndarray, context: Mapping[str, Any] | None = None) -> ModuleResult:
    """Retain the original aspect-ratio baseline for callers without templates."""
    context = context or {}
    array = np.asarray(image)
    if array.ndim < 2:
        raise ValueError("image must have height and width")
    height, width = array.shape[:2]
    ratio = width / height
    risk = 0.0 if 1.2 <= ratio <= 2.0 else min(1.0, abs(ratio - 1.6) / 1.6)
    reasons = () if risk < 0.4 else ("document aspect ratio is atypical",)
    ocr_result = context.get("ocr_result")
    detections = (
        ocr_result.detections
        if isinstance(ocr_result, OCRResult)
        else _ocr_detections(context)
    )
    return ModuleResult(
        "layout",
        risk,
        0.7,
        heatmap=[[risk]],
        reasons=reasons,
        metadata={"aspect_ratio": ratio, "ocr_detection_count": len(detections)},
    )


__all__ = ["LayoutModule", "assess_layout", "build_template", "load_template", "save_template"]
