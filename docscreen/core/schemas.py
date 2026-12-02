"""Typed contracts shared by evidence modules and screening reports."""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np


class _ReasonList(list[str]):
    """List that remains compatible with the legacy tuple comparison."""

    def __eq__(self, other: object) -> bool:
        return list(self) == list(other) if isinstance(other, (list, tuple)) else False


class DocType(StrEnum):
    """Supported identity document classes."""

    AADHAAR = "aadhaar"
    PAN = "pan"
    PASSPORT = "passport"
    DRIVING_LICENCE = "driving_licence"
    OTHER = "other"


class Verdict(StrEnum):
    """Human-review outcome categories."""

    GENUINE_LIKELY = "GENUINE_LIKELY"
    SUSPICIOUS = "SUSPICIOUS"
    LIKELY_MANIPULATED = "LIKELY_MANIPULATED"
    RECAPTURE_NEEDED = "RECAPTURE_NEEDED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class EvidenceStatus(StrEnum):
    """Whether a module obtained evidence for this screening."""

    RAN = "ran"
    NOT_RUN = "not_run"
    NOT_APPLICABLE = "not_applicable"


@dataclass(frozen=True)
class Region:
    """A suspicious image region in pixel or normalized coordinates."""

    x: float
    y: float
    w: float
    h: float
    score: float
    label: str

    def __post_init__(self) -> None:
        if self.w < 0 or self.h < 0:
            raise ValueError("region width and height must be non-negative")
        if not 0.0 <= self.score <= 1.0:
            raise ValueError("region score must be between 0 and 1")


@dataclass(frozen=True, init=False)
class ModuleResult:
    """Evidence returned by one module."""

    name: str
    score: float | None
    confidence: float
    available: bool
    evidence_status: EvidenceStatus
    reasons: list[str]
    regions: list[Region]
    heatmap: np.ndarray | None
    details: dict[str, Any]

    def __init__(
        self,
        name: str,
        score: float | None,
        confidence: float,
        available: bool | list[list[float]] = True,
        reasons: list[str] | tuple[str, ...] = (),
        regions: list[Region] | tuple[Region, ...] = (),
        heatmap: np.ndarray | None = None,
        details: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        evidence_status: EvidenceStatus | str = EvidenceStatus.RAN,
    ) -> None:
        # Accept the previous positional form (name, score, confidence, heatmap, reasons).
        if isinstance(available, list):
            heatmap = np.asarray(available, dtype=np.float64)
            available = True
        status = EvidenceStatus(evidence_status)
        if not available and status is EvidenceStatus.RAN:
            status = EvidenceStatus.NOT_RUN
        if status is not EvidenceStatus.RAN:
            score = None
            confidence = 0.0
            heatmap = None
        elif score is None:
            raise ValueError("ran evidence must include a risk score")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "score", score)
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "available", bool(available and status is EvidenceStatus.RAN))
        object.__setattr__(self, "evidence_status", status)
        object.__setattr__(self, "reasons", _ReasonList(reasons))
        object.__setattr__(self, "regions", list(regions))
        if heatmap is not None and not isinstance(heatmap, np.ndarray):
            heatmap = np.asarray(heatmap, dtype=np.float64)
        object.__setattr__(self, "heatmap", heatmap)
        object.__setattr__(self, "details", dict(details or metadata or {}))
        for field_name, value in (("score", score), ("confidence", confidence)):
            if value is None and field_name == "score":
                continue
            if not 0.0 <= value <= 1.0:
                label = "risk" if field_name == "score" else field_name
                raise ValueError(f"{label} must be between 0 and 1")

    @property
    def module(self) -> str:
        """Backward-compatible alias for the module name."""
        return self.name

    @property
    def risk(self) -> float | None:
        """Backward-compatible alias for the suspiciousness score."""
        return self.score

    @property
    def metadata(self) -> dict[str, Any]:
        """Backward-compatible alias for module details."""
        return self.details

    def to_dict(self) -> dict[str, Any]:
        """Serialize the result without requiring NumPy encoders."""
        return {
            "name": self.name,
            "score": self.score,
            "confidence": self.confidence,
            "available": self.available,
            "evidence_status": self.evidence_status.value,
            "reasons": self.reasons,
            "regions": [region.__dict__ for region in self.regions],
            "heatmap": self.heatmap.tolist() if self.heatmap is not None else None,
            "details": self.details,
        }


@dataclass(frozen=True)
class ScreeningReport:
    """Complete evidence report presented to a human reviewer."""

    doc_type: DocType
    quality_result: ModuleResult
    module_results: list[ModuleResult]
    risk_score: float
    confidence: float
    verdict: Verdict
    reasons: list[str] = field(default_factory=list)
    heatmap: np.ndarray | list[list[float]] | None = None
    timings: dict[str, float] = field(default_factory=dict)
    evidence_coverage: float = 1.0

    def __post_init__(self) -> None:
        for name, value in (
            ("risk_score", self.risk_score),
            ("confidence", self.confidence),
            ("evidence_coverage", self.evidence_coverage),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        object.__setattr__(self, "reasons", _ReasonList(self.reasons))

    @property
    def risk(self) -> float:
        """Backward-compatible risk alias."""
        return self.risk_score

    @property
    def modules(self) -> tuple[ModuleResult, ...]:
        """Backward-compatible module collection alias."""
        return tuple(self.module_results)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report for API responses."""
        return {
            "doc_type": self.doc_type.value,
            "quality_result": self.quality_result.to_dict(),
            "module_results": [result.to_dict() for result in self.module_results],
            "risk_score": self.risk_score,
            "confidence": self.confidence,
            "verdict": self.verdict.value,
            "evidence_coverage": self.evidence_coverage,
            "reasons": self.reasons,
            "heatmap": (
                self.heatmap.tolist() if isinstance(self.heatmap, np.ndarray) else self.heatmap
            ),
            "timings": self.timings,
        }


ScreeningResult = ScreeningReport
