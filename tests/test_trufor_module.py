"""Tests for the optional TruFor evidence adapter."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from docscreen.forensics.trufor_module import TruForModule


class MockTruFor:
    """Small model-shaped stub returning official TruFor-style outputs."""

    def __init__(self) -> None:
        self.input_shape: tuple[int, ...] | None = None

    def __call__(self, value: torch.Tensor, save_np: bool = False) -> tuple[torch.Tensor, ...]:
        self.input_shape = tuple(value.shape)
        prediction = torch.zeros((1, 2, 4, 6))
        prediction[:, 1, 1:3, 2:4] = 4
        confidence = torch.ones((1, 1, 4, 6))
        detection = torch.tensor([2.0])
        return prediction, confidence, detection, None


def test_mocked_trufor_resizes_and_returns_original_space_outputs() -> None:
    model = MockTruFor()
    result = TruForModule(model=model, max_image_side=10).run(
        np.zeros((20, 40, 3), dtype=np.uint8), {}
    )

    assert result.available
    assert result.heatmap is not None
    assert result.heatmap.shape == (20, 40)
    assert np.asarray(result.details["confidence_map"]).shape == (20, 40)
    assert result.score > 0.5
    assert result.regions
    assert model.input_shape == (1, 3, 5, 10)


def test_trufor_missing_weights_is_unavailable(tmp_path: Path) -> None:
    result = TruForModule(weights_path=tmp_path / "missing.pth").run(
        np.zeros((12, 12, 3), dtype=np.uint8), {}
    )

    assert not result.available
    assert "weights are missing" in result.reasons[0]


TRUFOR_WEIGHTS = Path("weights/trufor/trufor.pth")


@pytest.mark.skipif(
    not TRUFOR_WEIGHTS.is_file() or not os.environ.get("TRUFOR_REPO"),
    reason="TruFor weights or official repository are absent",
)
def test_trufor_real_weight_smoke() -> None:
    """Run a real checkpoint when the manually installed official weights exist."""
    result = TruForModule(repo_path=os.environ["TRUFOR_REPO"]).run(
        np.zeros((64, 64, 3), dtype=np.uint8), {}
    )
    assert result.available
    assert result.heatmap is not None
    assert result.heatmap.shape == (64, 64)
