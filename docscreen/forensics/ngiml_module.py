"""Optional CPU inference adapter for the official NGIML runtime."""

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
            Region(float(x), float(y), float(width), float(height), score, "NGIML anomaly")
        )
    return sorted(regions, key=lambda region: region.score, reverse=True)[:20]


def _as_numpy(value: object) -> np.ndarray:
    """Convert a tensor-like output to a NumPy array."""
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach().cpu().numpy()
    return np.asarray(value)


class NGIMLModule(PretrainedEvidenceModule):
    """Run the official NGIML inference runtime on CPU."""

    name = "ngiml"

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
        if device != "cpu":
            raise ValueError("NGIML is configured for CPU inference only")
        configured_repo = repo_path or os.environ.get("NGIML_REPO")
        self.repo_path = Path(configured_repo) if configured_repo else None
        loader = model_loader or self._load_official_model
        super().__init__(
            "ngiml",
            weights_path=weights_path,
            loader=loader,
            device="cpu",
            max_image_side=max_image_side,
        )
        if model is not None:
            self._loaded_model = model
            self._load_attempted = True

    def _load_official_model(self, path: Path) -> Any:
        """Load a checkpoint with the official NGIML runtime."""
        import torch

        if self.repo_path is not None:
            repo = str(self.repo_path.resolve())
            if repo not in sys.path:
                sys.path.insert(0, repo)
        try:
            runtime = import_module("src.runtime")
            return runtime.load_model_from_checkpoint(path, device=torch.device("cpu"))
        except ImportError as error:
            raise RuntimeError(
                "official NGIML runtime is unavailable; configure repo_path to juhenes/ngiml-infer"
            ) from error

    @staticmethod
    def _mock_probability(model: Any, image: np.ndarray) -> np.ndarray:
        """Support injected test models without requiring the official runtime."""
        import torch

        tensor = torch.from_numpy(image.transpose(2, 0, 1).copy()).float().div(255.0)
        output = model(tensor.unsqueeze(0))
        if isinstance(output, (tuple, list)):
            output = output[0]
        probability = _as_numpy(output)
        while probability.ndim > 2 and probability.shape[0] == 1:
            probability = probability[0]
        if probability.ndim == 3 and probability.shape[0] == 1:
            probability = probability[0]
        if float(probability.min(initial=0.0)) < 0.0 or float(probability.max(initial=0.0)) > 1.0:
            probability = 1.0 / (1.0 + np.exp(-np.clip(probability, -40.0, 40.0)))
        return probability.astype(np.float32)

    @timed
    def infer(
        self, image: np.ndarray, _context: Mapping[str, Any], model: Any
    ) -> ModuleResult:
        """Return the NGIML probability heatmap, image score, and regions."""
        array = np.asarray(image)
        if array.ndim != 3 or array.shape[2] < 3 or array.size == 0:
            raise ValueError("image must be a non-empty RGB array")
        original_shape = array.shape[:2]
        if isinstance(model, tuple) and len(model) == 3:
            runtime_model, runtime_device, checkpoint_info = model
            runtime = import_module("src.runtime")
            import torch

            source = torch.from_numpy(array[:, :, :3].copy()).float().div(255.0)
            working, _ = runtime.resize_image_for_inference(
                source, resize_max_side=self.max_image_side
            )
            normalization = runtime.resolve_normalization_mode_for_inference(
                checkpoint_train_config=checkpoint_info.get("train_config"),
                default_mode="imagenet",
            )
            crop_size = runtime.resolve_center_crop_size(checkpoint_info)
            prepared, transform = runtime.prepare_image_for_inference_mode(working, crop_size)
            probability = runtime.predict_probability_map(
                runtime_model,
                prepared,
                runtime_device,
                normalization_mode=normalization,
            )
            probability, _ = runtime.finalize_probability_for_inference_mode(probability, transform)
            heatmap = probability.detach().cpu().numpy()
        else:
            working = array[:, :, :3]
            if max(array.shape[:2]) > self.max_image_side:
                scale = self.max_image_side / max(array.shape[:2])
                working = cv2.resize(
                    working, (round(array.shape[1] * scale), round(array.shape[0] * scale))
                )
            heatmap = self._mock_probability(model, working)
        heatmap = cv2.resize(
            np.clip(heatmap, 0.0, 1.0),
            (original_shape[1], original_shape[0]),
            interpolation=cv2.INTER_LINEAR,
        ).astype(np.float32)
        score = float(np.mean(heatmap))
        regions = _regions(heatmap)
        reasons = [
            f"NGIML estimates a {score:.0%} image-level manipulation score.",
            (
                f"NGIML localized suspicious content in {len(regions)} region(s)."
                if regions
                else "NGIML did not localize a strong suspicious region."
            ),
        ]
        return ModuleResult(
            self.name,
            score,
            float(np.max(heatmap)),
            reasons=reasons,
            regions=regions,
            heatmap=heatmap,
            details={
                "checkpoint": self.weights_path.name,
                "device": "cpu",
                "max_image_side": self.max_image_side,
            },
        )
