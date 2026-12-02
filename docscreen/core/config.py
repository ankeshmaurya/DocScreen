"""Configuration loading helpers."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class AppConfig:
    """Typed access to the project YAML configuration."""

    seed: int
    document_types: tuple[str, ...]
    review_risk: float
    reject_risk: float
    max_reasons: int
    ocr: dict[str, Any]
    models: dict[str, Any]
    face: dict[str, Any]
    fusion: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        """Provide mapping-style compatibility for configuration consumers."""
        values = {
            "seed": self.seed,
            "document_types": list(self.document_types),
            "thresholds": {
                "review_risk": self.review_risk,
                "reject_risk": self.reject_risk,
            },
            "pipeline": {"max_reasons": self.max_reasons},
            "ocr": self.ocr,
            "models": self.models,
            "face": self.face,
            "fusion": self.fusion,
        }
        return values[key]


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load typed configuration, defaulting to the repository config."""
    config_path = Path(path) if path else Path(__file__).parents[2] / "configs" / "default.yaml"
    with config_path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError("configuration root must be a mapping")
    thresholds = data.get("thresholds", {})
    pipeline = data.get("pipeline", {})
    return AppConfig(
        seed=int(data.get("seed", 42)),
        document_types=tuple(data.get("document_types", ())),
        review_risk=float(thresholds.get("review_risk", 0.5)),
        reject_risk=float(thresholds.get("reject_risk", 0.8)),
        max_reasons=int(pipeline.get("max_reasons", 5)),
        ocr=dict(data.get("ocr", {})),
        models=dict(data.get("models", {})),
        face=dict(data.get("face", {})),
        fusion=dict(data.get("fusion", {})),
    )
