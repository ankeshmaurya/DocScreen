"""Smoke tests for the optional NGIML evidence module."""

from pathlib import Path

import numpy as np
import pytest

from docscreen.forensics.ngiml_module import NGIMLModule

pytest.importorskip("torch")


class MockNGIML:
    """Small probability-map model for adapter tests."""

    def __call__(self, value: object) -> np.ndarray:
        return np.full((1, 1, 4, 4), 0.8, dtype=np.float32)


def test_ngiml_mock_returns_original_size_heatmap() -> None:
    result = NGIMLModule(model=MockNGIML(), max_image_side=10).run(
        np.zeros((20, 40, 3), dtype=np.uint8), {}
    )

    assert result.available
    assert result.heatmap is not None
    assert result.heatmap.shape == (20, 40)
    assert result.score == pytest.approx(0.8)
    assert result.regions


def test_ngiml_missing_weights_is_unavailable(tmp_path: Path) -> None:
    result = NGIMLModule(weights_path=tmp_path / "missing.pt").run(
        np.zeros((8, 8, 3), dtype=np.uint8), {}
    )

    assert not result.available
    assert "weights are missing" in result.reasons[0]


NGIML_WEIGHTS = Path("weights/ngiml/CASIA2-EffNet-42.pt")


@pytest.mark.skipif(not NGIML_WEIGHTS.is_file(), reason="NGIML weights are absent")
def test_ngiml_real_weight_smoke() -> None:
    result = NGIMLModule().run(np.zeros((64, 64, 3), dtype=np.uint8), {})
    assert result.available
    assert result.heatmap is not None
    assert result.heatmap.shape == (64, 64)
