"""Dependency-ordered evidence pipeline and legacy fusion helper."""

from collections.abc import Iterable, Mapping
from typing import Any

import cv2
import numpy as np

from docscreen.core.base import EvidenceModule, safe_run
from docscreen.core.schemas import (
    DocType,
    EvidenceStatus,
    ModuleResult,
    ScreeningReport,
    Verdict,
)


class EvidencePipeline:
    """Register and execute evidence modules in dependency order."""

    def __init__(self) -> None:
        self._modules: dict[str, EvidenceModule] = {}

    def register(self, module: EvidenceModule) -> None:
        """Register a module by its unique name."""
        if module.name in self._modules:
            raise ValueError(f"module already registered: {module.name}")
        self._modules[module.name] = module

    def ordered_modules(self) -> tuple[EvidenceModule, ...]:
        """Return modules in topological dependency order."""
        ordered: list[EvidenceModule] = []
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(name: str) -> None:
            if name in visiting:
                raise ValueError(f"cyclic module dependency involving {name}")
            if name in visited:
                return
            if name not in self._modules:
                raise ValueError(f"unregistered module dependency: {name}")
            visiting.add(name)
            for dependency in self._modules[name].requires:
                visit(dependency)
            visiting.remove(name)
            visited.add(name)
            ordered.append(self._modules[name])

        for name in self._modules:
            visit(name)
        return tuple(ordered)

    def run(
        self, image: np.ndarray, context: Mapping[str, Any] | None = None
    ) -> list[ModuleResult]:
        """Run registered modules and return results in dependency order."""
        execution_context: dict[str, Any] = dict(context or {})
        results: list[ModuleResult] = []
        for module in self.ordered_modules():
            result = safe_run(module, image, execution_context)
            results.append(result)
            execution_context[module.name] = result
        return results


def _merge_heatmaps(heatmaps: list[np.ndarray]) -> list[list[float]] | None:
    """Average spatial heat maps after resizing them to one common grid.

    Scalar placeholder maps (single value) carry no location information and are skipped,
    so modules with different map resolutions can be combined safely.
    """
    spatial = []
    for value in heatmaps:
        array = np.asarray(value, dtype=np.float64)
        if array.ndim > 2:
            array = np.squeeze(array)
        if array.ndim == 2 and array.size > 1:
            spatial.append(array)
    if not spatial:
        return None
    height = max(item.shape[0] for item in spatial)
    width = max(item.shape[1] for item in spatial)
    resized = [
        item
        if item.shape == (height, width)
        else cv2.resize(item, (width, height), interpolation=cv2.INTER_LINEAR)
        for item in spatial
    ]
    return np.clip(np.mean(np.stack(resized), axis=0), 0.0, 1.0).tolist()


def fuse_results(
    results: Iterable[ModuleResult],
    max_reasons: int = 5,
    doc_type: DocType = DocType.OTHER,
    weights: Mapping[str, float] | None = None,
    minimum_evidence_coverage: float = 0.35,
    review_risk: float = 0.5,
    reject_risk: float = 0.8,
) -> ScreeningReport:
    """Build a report from evidence; model fusion can replace this later."""
    items = tuple(results)
    if not items:
        raise ValueError("at least one module result is required")
    if not 0.0 <= minimum_evidence_coverage <= 1.0:
        raise ValueError("minimum_evidence_coverage must be between 0 and 1")
    if weights is None:
        from docscreen.core.config import load_config

        configured = dict(load_config().fusion.get("weights", {}))
    else:
        configured = dict(weights)
    if not any(item.name in configured for item in items):
        configured = {item.name: 1.0 for item in items if item.evidence_status is EvidenceStatus.RAN}
    total_weight = sum(configured.values())
    available = tuple(
        item
        for item in items
        if item.evidence_status is EvidenceStatus.RAN and item.score is not None
    )
    ran_weight = sum(configured.get(item.name, 0.0) for item in available)
    coverage = ran_weight / total_weight if total_weight else 0.0
    weighted = sum(item.confidence * configured.get(item.name, 0.0) for item in available)
    risk = (
        sum(item.score * item.confidence * configured.get(item.name, 0.0) for item in available)
        / weighted
        if weighted
        else 0.0
    )
    scores = [float(item.score) for item in available if item.score is not None]
    agreement = 1.0 - min(1.0, float(np.std(scores)) * 2.0) if len(scores) > 1 else 0.5
    quality = next((item for item in items if item.name == "quality"), items[0])
    quality_factor = 1.0 - float(quality.score) if quality.score is not None else 0.5
    mean_module_confidence = (
        sum(item.confidence * configured.get(item.name, 0.0) for item in available) / ran_weight
        if ran_weight
        else 0.0
    )
    confidence = float(
        np.clip((0.5 * mean_module_confidence + 0.25 * agreement + 0.25 * quality_factor) * coverage, 0, 1)
    )
    reasons = list(
        dict.fromkeys(reason for item in available for reason in item.reasons)
    )[:max_reasons]
    heatmap = _merge_heatmaps(
        [item.heatmap for item in available if item.heatmap is not None]
    )
    verdict = Verdict.GENUINE_LIKELY
    if quality.details.get("recommendation") == "RECAPTURE_NEEDED":
        verdict = Verdict.RECAPTURE_NEEDED
    elif coverage < minimum_evidence_coverage:
        verdict = Verdict.INSUFFICIENT_EVIDENCE
        reasons = (reasons + ["Not enough evidence to judge"])[:max_reasons]
    elif risk >= reject_risk:
        verdict = Verdict.LIKELY_MANIPULATED
    elif risk >= review_risk:
        verdict = Verdict.SUSPICIOUS
    timings = {
        item.name: float(item.details["duration_ms"])
        for item in items
        if "duration_ms" in item.details
    }
    return ScreeningReport(
        doc_type,
        quality,
        list(items),
        risk,
        confidence,
        verdict,
        reasons,
        heatmap,
        timings,
        coverage,
    )
