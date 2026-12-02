"""Tests for the shared screening contract."""

import pytest

from docscreen.core.config import load_config
from docscreen.core.pipeline import fuse_results
from docscreen.core.reproducibility import set_seed
from docscreen.core.schemas import ModuleResult


def test_module_result_validates_ranges() -> None:
    result = ModuleResult("quality", 0.2, 0.9, [[0.1]], ("clear image",))
    assert result.module == "quality"


def test_module_result_rejects_invalid_risk() -> None:
    with pytest.raises(ValueError, match="risk"):
        ModuleResult("quality", 1.1, 0.9)


def test_fusion_is_confidence_weighted() -> None:
    result = fuse_results(
        [
            ModuleResult("a", 0.2, 1.0, [[0.2, 0.4]], ("a",)),
            ModuleResult("b", 0.8, 0.5, [[0.4, 0.6]], ("b",)),
        ]
    )
    assert result.risk == pytest.approx(0.4)
    assert result.reasons == ("a", "b")
    assert result.heatmap == [[0.30000000000000004, 0.5]]


def test_config_is_yaml(tmp_path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("seed: 42\n", encoding="utf-8")
    assert load_config(config)["seed"] == 42


def test_seed_is_deterministic() -> None:
    import numpy as np

    set_seed(42)
    first = np.random.random()
    set_seed(42)
    assert np.random.random() == first
