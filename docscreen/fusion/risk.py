"""Risk, confidence, abstention, and quality-first verdict logic."""

from collections.abc import Iterable

from docscreen.core.config import load_config
from docscreen.core.schemas import (
    DocType,
    EvidenceStatus,
    ModuleResult,
    ScreeningReport,
    Verdict,
)
from docscreen.fusion.calibration import estimate_confidence


def risk_report(
    results: Iterable[ModuleResult],
    probability: float,
    *,
    doc_type: DocType = DocType.OTHER,
    confidence_threshold: float = 0.35,
    review_risk: float = 0.5,
    reject_risk: float = 0.8,
    max_reasons: int = 5,
) -> ScreeningReport:
    """Convert calibrated probability into a human-review screening report."""
    items = list(results)
    if not items:
        raise ValueError("at least one module result is required")
    probability = max(0.0, min(1.0, float(probability)))
    quality = next((item for item in items if item.name == "quality"), items[0])
    weights = load_config().fusion.get("weights", {})
    total_weight = sum(float(value) for value in weights.values())
    coverage = (
        sum(
            float(weights.get(item.name, 0.0))
            for item in items
            if item.evidence_status is EvidenceStatus.RAN and item.score is not None
        )
        / total_weight
        if total_weight
        else 0.0
    )
    confidence = estimate_confidence(items, probability)
    if quality.details.get("recommendation") == "RECAPTURE_NEEDED":
        verdict = Verdict.RECAPTURE_NEEDED
    elif coverage < float(load_config().fusion.get("minimum_evidence_coverage", 0.35)):
        verdict = Verdict.INSUFFICIENT_EVIDENCE
    elif confidence < confidence_threshold:
        verdict = Verdict.SUSPICIOUS
    elif probability >= reject_risk:
        verdict = Verdict.LIKELY_MANIPULATED
    elif probability >= review_risk:
        verdict = Verdict.SUSPICIOUS
    else:
        verdict = Verdict.GENUINE_LIKELY
    reasons = list(
        dict.fromkeys(
            reason
            for item in items
            if item.evidence_status is EvidenceStatus.RAN
            for reason in item.reasons
        )
    )[:max_reasons]
    if verdict is Verdict.INSUFFICIENT_EVIDENCE:
        reasons = (reasons + ["Not enough evidence to judge"])[:max_reasons]
    return ScreeningReport(
        doc_type=doc_type,
        quality_result=quality,
        module_results=items,
        risk_score=probability,
        confidence=confidence,
        verdict=verdict,
        evidence_coverage=coverage,
        reasons=reasons,
        heatmap=None,
        timings={},
    )
