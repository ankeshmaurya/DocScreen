"""PaddleOCR PP-DocLayoutV3 as a secondary layout signal."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from docscreen.core.schemas import ModuleResult, Region
from docscreen.layout.analysis import LayoutModule, _iou
from docscreen.models_hub.base import PretrainedEvidenceModule

_CATEGORIES = ("photo", "text", "seal")
_WEIGHT = 0.2


def _category(label: str) -> str | None:
    value = label.lower()
    if any(token in value for token in ("seal", "stamp", "emblem", "logo", "signature", "qr")):
        return "seal"
    if any(token in value for token in ("text", "title", "paragraph", "table", "list")):
        return "text"
    if any(token in value for token in ("image", "photo", "figure", "picture")):
        return "photo"
    return None


def _coordinates(value: Any) -> tuple[float, float, float, float] | None:
    array = np.asarray(value, dtype=float)
    if array.size == 4:
        x, y, second, fourth = (float(item) for item in array.ravel())
        if second >= x and fourth >= y:
            return x, y, second - x, fourth - y
        return x, y, second, fourth
    if array.size >= 8:
        points = array.reshape(-1, 2)
        left, top = points.min(axis=0)
        right, bottom = points.max(axis=0)
        return float(left), float(top), float(right - left), float(bottom - top)
    return None


def _as_mapping(value: Any) -> Mapping[str, Any] | None:
    if isinstance(value, Mapping):
        return value
    payload = getattr(value, "json", None)
    if callable(payload):
        payload = payload()
    if isinstance(payload, str):
        payload = json.loads(payload)
    if isinstance(payload, Mapping):
        nested = payload.get("res")
        if isinstance(nested, Mapping):
            return nested
        return payload
    result = getattr(value, "res", None)
    return result if isinstance(result, Mapping) else None


def _detections(result: Any) -> list[dict[str, Any]]:
    mapping = _as_mapping(result) or {}
    boxes = mapping.get("boxes", mapping.get("dt_polys", ()))
    parsed: list[dict[str, Any]] = []
    for box in boxes if isinstance(boxes, (list, tuple)) else ():
        item = box if isinstance(box, Mapping) else {}
        label = str(item.get("label", item.get("class", "")))
        category = _category(label)
        coordinates = item.get("coordinate", item.get("bbox", box))
        parsed_box = _coordinates(coordinates)
        if category is not None and parsed_box is not None:
            parsed.append(
                {
                    "label": label,
                    "category": category,
                    "box": parsed_box,
                    "score": float(item.get("score", item.get("confidence", 0.0))),
                }
            )
    return parsed


class PPDocLayoutModule(PretrainedEvidenceModule):
    """Compare PP-DocLayoutV3 detections with the existing template layout."""

    name = "pp_doclayoutv3"

    def __init__(
        self,
        templates: Mapping[str, Mapping[str, Any]] | str | Path,
        *,
        weights_path: str | Path | None = None,
        loader: Callable[[Path], Any] | None = None,
        max_image_side: int = 1600,
    ) -> None:
        super().__init__(
            "pp_doclayoutv3",
            weights_path=weights_path,
            loader=loader or self._load_paddle_model,
            device="cpu",
            max_image_side=max_image_side,
        )
        self.template_module = LayoutModule(templates)

    @staticmethod
    def _load_paddle_model(path: Path) -> Any:
        if not path.is_file():
            raise FileNotFoundError(f"PP-DocLayoutV3 weights are missing: {path}")
        parameters = path.with_suffix(".pdiparams")
        if not parameters.is_file():
            raise FileNotFoundError(
                f"PP-DocLayoutV3 parameters are missing: {parameters}"
            )
        from paddleocr import LayoutDetection

        return LayoutDetection(
            model_name="PP-DocLayoutV3",
            model_dir=str(path.parent),
            device="cpu",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
        )

    def _run_detector(self, model: Any, image: np.ndarray) -> list[dict[str, Any]]:
        height, width = image.shape[:2]
        scale = min(1.0, self.max_image_side / max(height, width))
        resized = (
            image
            if scale == 1.0
            else cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))))
        )
        output = model.predict(resized)
        if not isinstance(output, (list, tuple)):
            output = [output]
        detections = _detections(output[0]) if output else []
        for detection in detections:
            x, y, w, h = detection["box"]
            detection["box"] = (x / scale, y / scale, w / scale, h / scale)
        return detections

    @staticmethod
    def _template_boxes(
        template: Mapping[str, Any], category: str
    ) -> list[tuple[float, float, float, float]]:
        elements = template.get("elements", {})
        if not isinstance(elements, Mapping):
            return []
        names = {
            "photo": ("photo",),
            "text": ("text_fields",),
            "seal": ("logo", "signature", "qr_code"),
        }[category]
        boxes = []
        for name in names:
            entry = elements.get(name)
            if isinstance(entry, Mapping):
                box = entry.get("box")
                if isinstance(box, (list, tuple)) and len(box) == 4:
                    boxes.append(tuple(float(value) for value in box))
        return boxes

    def infer(
        self, image: np.ndarray, context: Mapping[str, Any], model: Any
    ) -> ModuleResult:
        template_result = self.template_module.run(image, context)
        if not template_result.available:
            return ModuleResult(
                self.name,
                0.0,
                0.0,
                available=False,
                reasons=["PP-DocLayoutV3 requires an available template layout result"],
                details={"template_result": template_result.to_dict()},
            )
        detections = self._run_detector(model, image)
        height, width = image.shape[:2]
        context_doc_type = context.get("doc_type", "other")
        doc_type = str(getattr(context_doc_type, "value", context_doc_type)).lower()
        template = self.template_module.templates.get(doc_type, {})
        reasons: list[str] = []
        regions: list[Region] = []
        disagreements: list[float] = []
        for category in _CATEGORIES:
            actual = [
                (
                    item["box"][0] / width,
                    item["box"][1] / height,
                    item["box"][2] / width,
                    item["box"][3] / height,
                )
                for item in detections
                if item["category"] == category
            ]
            expected = self._template_boxes(template, category)
            if not expected:
                continue
            disagreement = (
                1.0
                if not actual
                else 1.0
                - max(
                    _iou(template_box, detected_box)
                    for template_box in expected
                    for detected_box in actual
                )
            )
            disagreements.append(disagreement)
            if disagreement >= 0.25:
                reasons.append(f"PP-DocLayoutV3 disagrees with the template for {category} regions")
                for item in detections:
                    if item["category"] == category:
                        x, y, w, h = item["box"]
                        regions.append(
                            Region(
                                x,
                                y,
                                w,
                                h,
                                min(1.0, disagreement * _WEIGHT),
                                f"ppdoclayout:{category}",
                            )
                        )
        raw_score = float(np.mean(disagreements)) if disagreements else 0.0
        confidence = float(np.mean([item["score"] for item in detections])) if detections else 0.0
        return ModuleResult(
            self.name,
            min(1.0, raw_score * _WEIGHT),
            confidence,
            reasons=reasons,
            regions=regions,
            details={
                "weight": _WEIGHT,
                "detections": detections,
                "template_result": template_result.to_dict(),
                "raw_disagreement": raw_score,
            },
        )


__all__ = ["PPDocLayoutModule"]
