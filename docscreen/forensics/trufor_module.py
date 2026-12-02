"""Optional CPU inference adapter for the official GRIP-UNINA TruFor code."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Mapping
from importlib import import_module
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from docscreen.core.base import timed
from docscreen.core.schemas import ModuleResult, Region
from docscreen.models_hub.base import PretrainedEvidenceModule


def _resize_for_inference(
    image: np.ndarray, max_image_side: int
) -> tuple[np.ndarray, tuple[int, int]]:
    """Resize an RGB image without changing its aspect ratio."""
    if max_image_side <= 0:
        raise ValueError("max_image_side must be positive")
    height, width = image.shape[:2]
    largest_side = max(height, width)
    if largest_side <= max_image_side:
        return image, (height, width)
    scale = max_image_side / largest_side
    resized = cv2.resize(image, (round(width * scale), round(height * scale)))
    return resized, (height, width)


def _tensor_array(value: object | None) -> np.ndarray | None:
    """Convert a Torch or NumPy output to a NumPy array."""
    if value is None:
        return None
    detached = getattr(value, "detach", None)
    if callable(detached):
        value = detached().cpu().numpy()
    return np.asarray(value)


def _probability(value: np.ndarray, *, axis: int | None = None) -> np.ndarray:
    """Convert logits to probabilities while preserving already-probabilistic data."""
    array = value.astype(np.float32)
    if axis is not None:
        shifted = array - np.max(array, axis=axis, keepdims=True)
        exponent = np.exp(shifted)
        return exponent / np.sum(exponent, axis=axis, keepdims=True)
    if float(array.min(initial=0.0)) < 0.0 or float(array.max(initial=0.0)) > 1.0:
        return 1.0 / (1.0 + np.exp(-np.clip(array, -40.0, 40.0)))
    return array


def _localization_map(prediction: object) -> np.ndarray:
    """Normalize TruFor's two-class localization output."""
    array = _tensor_array(prediction)
    if array is None:
        raise ValueError("TruFor did not return a localization map")
    if array.ndim == 4 and array.shape[1] >= 2:
        return _probability(array, axis=1)[0, 1]
    while array.ndim > 2 and array.shape[0] == 1:
        array = array[0]
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    return _probability(array)


def _confidence_map(confidence: object | None, shape: tuple[int, int]) -> np.ndarray:
    """Normalize TruFor's confidence output, using zeros when it is absent."""
    array = _tensor_array(confidence)
    if array is None:
        return np.zeros(shape, dtype=np.float32)
    while array.ndim > 2 and array.shape[0] == 1:
        array = array[0]
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    return (1.0 / (1.0 + np.exp(-np.clip(array.astype(np.float32), -40.0, 40.0)))).astype(
        np.float32
    )


def _regions(heatmap: np.ndarray) -> list[Region]:
    """Convert high-scoring connected components into image-space regions."""
    threshold = max(float(np.quantile(heatmap, 0.98)), 0.5)
    binary = (heatmap >= threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    regions = []
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        if area < max(4, heatmap.size // 10000):
            continue
        score = float(heatmap[labels == index].mean())
        regions.append(
            Region(float(x), float(y), float(width), float(height), score, "TruFor anomaly")
        )
    return sorted(regions, key=lambda region: region.score, reverse=True)[:20]


class TruForModule(PretrainedEvidenceModule):
    """Run official TruFor inference on CPU with original-size localization."""

    name = "trufor"

    def __init__(
        self,
        weights_path: str | Path | None = None,
        *,
        repo_path: str | Path | None = None,
        model: Any | None = None,
        model_loader: Callable[[Path], Any] | None = None,
        device: str = "cpu",
        max_image_side: int = 1600,
    ) -> None:
        configured_repo = repo_path or os.environ.get("TRUFOR_REPO")
        self.repo_path = Path(configured_repo) if configured_repo else None
        loader = model_loader or self._load_official_model
        super().__init__(
            "trufor",
            weights_path=weights_path,
            loader=loader,
            device=device,
            max_image_side=max_image_side,
        )
        if model is not None:
            self._loaded_model = model
            self._load_attempted = True

    def _load_official_model(self, path: Path) -> Any:
        """Build the official model and load its state dictionary."""
        if self.repo_path is None:
            raise RuntimeError(
                "the official TruFor repository is not configured; pass repo_path "
                "to its TruFor_train_test directory"
            )
        import torch

        repo = str(self.repo_path.resolve())
        if repo not in sys.path:
            sys.path.insert(0, repo)
        try:
            config_module = import_module("lib.config")
            utils_module = import_module("lib.utils")
        except ImportError as error:
            raise RuntimeError(
                "official TruFor code is unavailable; configure repo_path to TruFor_train_test"
            ) from error
        model = utils_module.get_model(config_module.config)
        checkpoint = torch.load(path, map_location=torch.device(self.device))
        state_dict = (
            checkpoint.get("state_dict", checkpoint)
            if isinstance(checkpoint, dict)
            else checkpoint
        )
        model.load_state_dict(state_dict)
        return model.to(torch.device(self.device)).eval()

    @timed
    def infer(
        self, image: np.ndarray, _context: Mapping[str, Any], model: Any
    ) -> ModuleResult:
        """Run TruFor and return score, confidence map, heatmap, and regions."""
        array = np.asarray(image)
        if array.ndim != 3 or array.shape[2] < 3 or array.size == 0:
            raise ValueError("image must be a non-empty RGB array")
        original_shape = array.shape[:2]
        working, _ = _resize_for_inference(array[:, :, :3], self.max_image_side)
        import torch

        tensor = torch.from_numpy(working.transpose(2, 0, 1).copy()).float().div(256.0)
        tensor = tensor.unsqueeze(0).to(torch.device(self.device))
        with torch.no_grad():
            prediction, confidence, detection, _ = model(tensor, save_np=False)
        heatmap = _localization_map(prediction)
        confidence_map = _confidence_map(confidence, heatmap.shape)
        target_size = (original_shape[1], original_shape[0])
        heatmap = cv2.resize(heatmap, target_size, interpolation=cv2.INTER_LINEAR)
        confidence_map = cv2.resize(confidence_map, target_size, interpolation=cv2.INTER_LINEAR)
        heatmap = np.clip(heatmap, 0.0, 1.0).astype(np.float32)
        confidence_map = np.clip(confidence_map, 0.0, 1.0).astype(np.float32)
        detection_array = _tensor_array(detection)
        if detection_array is None:
            score = float(np.mean(heatmap))
        else:
            score = float(
                (1.0 / (1.0 + np.exp(-np.clip(detection_array, -40.0, 40.0)))).reshape(-1)[0]
            )
        reasons = []
        if score >= 0.5:
            reasons.append(f"TruFor estimates a {score:.0%} likelihood of manipulation.")
        else:
            reasons.append(f"TruFor estimates a {score:.0%} likelihood of manipulation.")
        regions = _regions(heatmap)
        if regions:
            reasons.append(f"TruFor localized suspicious content in {len(regions)} region(s).")
        else:
            reasons.append("TruFor did not localize a strong suspicious region.")
        return ModuleResult(
            self.name,
            score,
            float(np.mean(confidence_map)),
            reasons=reasons,
            regions=regions,
            heatmap=heatmap,
            details={
                "model_name": self.model_name,
                "confidence_map": confidence_map.tolist(),
                "localization_score": score,
                "device": self.device,
            },
        )
