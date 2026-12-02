"""Tests for schemas, safe execution, and dependency ordering."""

import json
from collections.abc import Mapping

import numpy as np
import pytest

from docscreen.core.base import EvidenceModule, safe_run, timed
from docscreen.core.config import load_config
from docscreen.core.pipeline import EvidencePipeline
from docscreen.core.schemas import DocType, ModuleResult, Region, ScreeningReport, Verdict


class FailingModule(EvidenceModule):
    name = "failing"

    def run(self, image: np.ndarray, context: Mapping[str, object]) -> ModuleResult:
        raise RuntimeError("expected failure")


class OrderedModule(EvidenceModule):
    def __init__(self, name: str, requires: tuple[str, ...] = ()) -> None:
        self.name = name
        self.requires = requires

    def run(self, image: np.ndarray, context: Mapping[str, object]) -> ModuleResult:
        return ModuleResult(self.name, 0.1, 0.8, details={"seen": list(context)})


def test_schema_serialization_is_json_safe() -> None:
    result = ModuleResult(
        "quality",
        0.2,
        0.9,
        regions=[Region(1, 2, 10, 12, 0.8, "blur")],
        heatmap=np.array([[0.2]]),
    )
    report = ScreeningReport(
        DocType.PAN, result, [result], 0.2, 0.9, Verdict.GENUINE_LIKELY, ["clear"]
    )
    serialized = json.dumps(report.to_dict())
    assert '"name": "quality"' in serialized
    assert '"doc_type": "pan"' in serialized


def test_safe_run_returns_unavailable_result() -> None:
    result = safe_run(FailingModule(), np.zeros((2, 2)), {})
    assert result.available is False
    assert result.name == "failing"
    assert "module failed" in result.reasons[0]


def test_timed_adds_duration() -> None:
    class TimedModule(EvidenceModule):
        name = "timed"

        @timed
        def run(self, image: np.ndarray, context: Mapping[str, object]) -> ModuleResult:
            return ModuleResult(self.name, 0.1, 0.8)

    assert "duration_ms" in TimedModule().run(np.zeros((1, 1)), {}).details


def test_pipeline_orders_dependencies() -> None:
    pipeline = EvidencePipeline()
    pipeline.register(OrderedModule("second", ("first",)))
    pipeline.register(OrderedModule("first"))
    results = pipeline.run(np.zeros((2, 2)))
    assert [result.name for result in results] == ["first", "second"]
    assert results[1].details["seen"] == ["first"]


def test_pipeline_rejects_missing_dependency() -> None:
    pipeline = EvidencePipeline()
    pipeline.register(OrderedModule("second", ("missing",)))
    with pytest.raises(ValueError, match="unregistered"):
        pipeline.ordered_modules()


def test_default_config_is_typed() -> None:
    config = load_config()
    assert config.seed == 42
    assert config["pipeline"]["max_reasons"] == 5


def test_heatmaps_of_different_sizes_can_be_fused() -> None:
    import numpy as np

    from docscreen.core.pipeline import _merge_heatmaps

    merged = _merge_heatmaps([np.ones((1, 1)), np.zeros((10, 20)), np.ones((5, 8))])
    assert np.asarray(merged).shape == (10, 20)
    assert _merge_heatmaps([np.ones((1, 1))]) is None
