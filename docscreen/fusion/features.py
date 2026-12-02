"""Fixed feature extraction from evidence-module results."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from docscreen.core.schemas import DocType, ModuleResult

LEGACY_MODULES = (
    "quality",
    "ocr",
    "forensics",
    "layout",
    "codes",
    "face",
    "metadata",
    "presentation",
)
PRETRAINED_MODULES = ("paddleocr", "trufor", "ngiml", "insightface", "ppdoclayout")
DEFAULT_MODULES = LEGACY_MODULES + PRETRAINED_MODULES
QUALITY_FEATURES = ("blur", "glare", "low_resolution", "photocopy", "screen_recapture")


@dataclass(frozen=True)
class FeatureVector:
    """Named, fixed-width representation used by fusion models."""

    values: np.ndarray
    names: tuple[str, ...]

    def to_dict(self) -> dict[str, float]:
        """Return a JSON-compatible feature mapping."""
        return {name: float(value) for name, value in zip(self.names, self.values, strict=False)}


def extract_features(
    results: Iterable[ModuleResult],
    *,
    doc_type: DocType | str = DocType.OTHER,
    module_names: Sequence[str] = DEFAULT_MODULES,
    ablate: str | None = None,
) -> FeatureVector:
    """Create score/confidence/availability, quality, and document-type features."""
    by_name = {result.name: result for result in results}
    names: list[str] = []
    values: list[float] = []
    for module in module_names:
        result = _module_result(by_name, module)
        if module == ablate:
            result = None
        names.extend((f"{module}.score", f"{module}.confidence", f"{module}.available"))
        values.extend(
            (
                float(result.score) if result and result.available and result.score is not None else 0.0,
                float(result.confidence) if result and result.available else 0.0,
                float(bool(result and result.available)),
            )
        )
    quality = None if ablate == "quality" else by_name.get("quality")
    quality_details = quality.details.get("quality_result", {}) if quality else {}
    for key in QUALITY_FEATURES:
        names.append(f"quality.{key}")
        default = (
            float(quality.score)
            if quality and quality.score is not None and key == "blur"
            else 0.0
        )
        values.append(float(quality_details.get(key, default)))
    selected = getattr(doc_type, "value", str(doc_type)).lower()
    for name in ("aadhaar", "pan", "passport", "driving_licence", "other"):
        names.append(f"doc_type.{name}")
        values.append(float(selected == name))
    return FeatureVector(np.asarray(values, dtype=np.float64), tuple(names))


def _module_result(
    results: dict[str, ModuleResult], module: str
) -> ModuleResult | None:
    """Resolve exact names and aliases used by cached legacy module outputs."""
    aliases = {
        "paddleocr": ("paddleocr", "ocr"),
        "insightface": ("insightface", "face"),
        "ppdoclayout": ("ppdoclayout", "pp_doclayoutv3"),
    }
    for name in aliases.get(module, (module,)):
        if name in results:
            return results[name]
    return None


def modules_without(
    module: str, module_names: Sequence[str] = DEFAULT_MODULES
) -> tuple[str, ...]:
    """Return a feature configuration with one module removed."""
    if module not in module_names:
        raise ValueError(f"module is not enabled: {module}")
    return tuple(name for name in module_names if name != module)


def feature_matrix(
    rows: Iterable[Iterable[ModuleResult]],
    *,
    doc_types: Sequence[DocType | str] | None = None,
    module_names: Sequence[str] = DEFAULT_MODULES,
    ablate: str | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Extract a 2D matrix and shared feature names from result rows."""
    rows = list(rows)
    doc_types = doc_types or [DocType.OTHER] * len(rows)
    vectors = [
        extract_features(row, doc_type=doc_type, module_names=module_names, ablate=ablate)
        for row, doc_type in zip(rows, doc_types, strict=False)
    ]
    if not vectors:
        vector = extract_features([], module_names=module_names)
        return np.empty((0, len(vector.names))), vector.names
    return np.stack([vector.values for vector in vectors]), vectors[0].names
