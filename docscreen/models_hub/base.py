"""Lazy-loading base class for optional pretrained evidence modules."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from docscreen.core.base import EvidenceModule
from docscreen.core.schemas import ModuleResult
from docscreen.models_hub.registry import MODEL_REGISTRY

logger = logging.getLogger(__name__)


class PretrainedEvidenceModule(EvidenceModule):
    """Load an optional model on first use and expose explicit unavailable evidence."""

    def __init__(
        self,
        model_name: str,
        *,
        weights_path: str | Path | None = None,
        loader: Callable[[Path], Any] | None = None,
        device: str = "cpu",
        max_image_side: int = 1600,
    ) -> None:
        if model_name not in MODEL_REGISTRY:
            raise KeyError(f"unknown pretrained model: {model_name}")
        self.model_name = model_name
        self.weights_path = Path(weights_path or MODEL_REGISTRY[model_name].path)
        self.loader = loader
        self.device = device
        self.max_image_side = max_image_side
        self._loaded_model: Any | None = None
        self._load_attempted = False

    def _load_model(self, path: Path) -> Any:
        """Load weights using an injected loader or torch when available."""
        if self.loader is not None:
            return self.loader(path)
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("torch is required to load this pretrained model") from error
        return torch.load(path, map_location="cpu", weights_only=False)

    def _ensure_model(self) -> Any:
        """Return the cached model or load it once."""
        if self._loaded_model is not None:
            return self._loaded_model
        self._load_attempted = True
        if not self.weights_path.is_file():
            raise FileNotFoundError(
                f"weights are missing at {self.weights_path}; run scripts/download_weights.py"
            )
        self._loaded_model = self._load_model(self.weights_path)
        return self._loaded_model

    def infer(self, image: np.ndarray, context: Mapping[str, Any], model: Any) -> ModuleResult:
        """Implement model-specific inference in a concrete module."""
        raise NotImplementedError("pretrained modules must implement infer()")

    def run(self, image: np.ndarray, context: Mapping[str, Any]) -> ModuleResult:
        """Load lazily and convert missing or failed weights into unavailable evidence."""
        try:
            model = self._ensure_model()
            return self.infer(image, context, model)
        except (FileNotFoundError, ImportError, OSError, RuntimeError, ValueError) as error:
            logger.warning("Pretrained model %s unavailable: %s", self.model_name, error)
            return ModuleResult(
                self.name,
                0.0,
                0.0,
                available=False,
                reasons=[f"{self.model_name} unavailable: {error}"],
                details={
                    "model_name": self.model_name,
                    "weights_path": str(self.weights_path),
                    "load_attempted": self._load_attempted,
                },
            )
