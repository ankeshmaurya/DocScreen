"""Deterministic weighted fusion for the visible demo."""

from collections.abc import Iterable, Mapping
from pathlib import Path

import yaml

from docscreen.core.config import load_config
from docscreen.core.pipeline import fuse_results
from docscreen.core.schemas import DocType, ModuleResult, ScreeningReport


def demo_weights(config_path: str | Path | None = None) -> dict[str, float]:
    """Load demo fusion weights from the project YAML configuration."""
    path = (
        Path(config_path) if config_path else Path(__file__).parents[2] / "configs" / "default.yaml"
    )
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return {
        str(key): float(value) for key, value in data.get("fusion", {}).get("weights", {}).items()
    }


def fuse_modules(
    results: Iterable[ModuleResult],
    *,
    doc_type: DocType = DocType.OTHER,
    weights: Mapping[str, float] | None = None,
    max_reasons: int = 5,
) -> ScreeningReport:
    """Fuse available evidence while routing poor captures to recapture."""
    config = load_config()
    return fuse_results(
        results,
        max_reasons=max_reasons,
        doc_type=doc_type,
        weights=weights or config.fusion.get("weights", {}),
        minimum_evidence_coverage=float(
            config.fusion.get("minimum_evidence_coverage", 0.35)
        ),
    )


def module_scores(report: ScreeningReport) -> dict[str, float]:
    """Return stable module score columns for demo summaries."""
    return {
        item.name: round(item.score, 6)
        for item in report.module_results
        if item.score is not None
    }
