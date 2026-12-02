"""Tests for optional pretrained model metadata and lazy loading."""

from pathlib import Path

import numpy as np

from docscreen.core.schemas import ModuleResult
from docscreen.models_hub.base import PretrainedEvidenceModule
from docscreen.models_hub.download import download_model, sha256_file
from docscreen.models_hub.registry import MODEL_REGISTRY


class MockModule(PretrainedEvidenceModule):
    """Small concrete module used to test the shared loader contract."""

    name = "mock_model"

    def infer(self, image: np.ndarray, context: dict, model: object) -> ModuleResult:
        return ModuleResult(
            self.name, float(model == "loaded"), 1.0, details={"shape": image.shape}
        )


def test_registry_contains_required_metadata() -> None:
    assert set(MODEL_REGISTRY) == {
        "paddleocr",
        "pp_doclayoutv3",
        "trufor",
        "ngiml",
        "insightface_buffalo_l",
    }
    assert all(
        spec["source"] and spec["task"] and spec["local_path"] for spec in MODEL_REGISTRY.values()
    )


def test_lazy_loader_caches_mocked_weights(tmp_path: Path) -> None:
    weights = tmp_path / "mock.weights"
    weights.write_bytes(b"weights")
    calls = []

    def loader(path: Path) -> str:
        calls.append(path)
        return "loaded"

    module = MockModule("trufor", weights_path=weights, loader=loader)
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    assert module.run(image, {}).available
    assert module.run(image, {}).available
    assert calls == [weights]


def test_missing_weights_are_explicitly_unavailable(tmp_path: Path) -> None:
    module = MockModule("ngiml", weights_path=tmp_path / "missing.pth", loader=lambda _: "loaded")
    result = module.run(np.zeros((4, 4, 3), dtype=np.uint8), {})
    assert not result.available
    assert "weights are missing" in result.reasons[0]
    assert result.details["load_attempted"]


def test_download_skips_existing_and_checksum_is_stable(tmp_path: Path, capsys) -> None:
    target = tmp_path / "paddleocr" / "paddleocr-model.tar"
    target.parent.mkdir()
    target.write_bytes(b"fixture")
    result = download_model("paddleocr", weights_dir=tmp_path)
    assert result == target
    assert sha256_file(target)
    assert "already present" in capsys.readouterr().out
