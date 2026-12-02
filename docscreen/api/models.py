"""Pydantic models for the rich screening API contract."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

VerdictValue = Literal[
    "GENUINE_LIKELY",
    "SUSPICIOUS",
    "LIKELY_MANIPULATED",
    "RECAPTURE_NEEDED",
    "INSUFFICIENT_EVIDENCE",
]
EvidenceStatusValue = Literal["ran", "not_run", "not_applicable"]


class ImageInfo(BaseModel):
    width: int
    height: int
    url: str


class QualityResponse(BaseModel):
    blur: float = Field(ge=0, le=1)
    glare: float = Field(ge=0, le=1)
    resolution: float = Field(ge=0, le=1)
    recapture_advice: list[str]


class ModuleResponse(BaseModel):
    name: str
    label: str
    available: bool
    status: EvidenceStatusValue
    unavailable_reason: str | None = None
    score: float | None = Field(default=None, ge=0, le=1)
    confidence: float = Field(ge=0, le=1)
    reasons: list[str]
    region_ids: list[int]


class ReasonResponse(BaseModel):
    id: str
    text: str
    severity: Literal["low", "medium", "high"]
    module: str
    region_ids: list[int]


class RegionResponse(BaseModel):
    id: int
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    w: float = Field(ge=0, le=1)
    h: float = Field(ge=0, le=1)
    label: str
    module: str
    score: float = Field(ge=0, le=1)


class LayerResponse(BaseModel):
    module: str
    label: str
    url: str


class FieldCheckResponse(BaseModel):
    rule: str
    passed: bool
    detail: str


class FieldResponse(BaseModel):
    name: str
    value: str | None
    masked_value: str | None
    status: Literal["ok", "warning", "failed", "unchecked"]
    checks: list[FieldCheckResponse]


class ThresholdsResponse(BaseModel):
    review: float = Field(default=0.5, ge=0, le=1)
    reject: float = Field(default=0.8, ge=0, le=1)


class ScreeningResponse(BaseModel):
    id: str
    created_at: datetime
    verdict: VerdictValue
    risk_score: float = Field(ge=0, le=1)
    confidence: float = Field(ge=0, le=1)
    evidence_coverage: float = Field(ge=0, le=1)
    risk_interval: tuple[float, float]
    doc_type: str
    image: ImageInfo
    quality: QualityResponse
    modules: list[ModuleResponse]
    reasons: list[ReasonResponse]
    regions: list[RegionResponse]
    layers: list[LayerResponse]
    fields: list[FieldResponse]
    timings_ms: dict[str, float]
    thresholds: ThresholdsResponse = Field(default_factory=ThresholdsResponse)
