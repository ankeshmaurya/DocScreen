"""Shared interfaces and data utilities for proposal baselines."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from docscreen.data.loaders import _read_image
from docscreen.data.manifest import ManifestRecord, read_manifest


@dataclass(frozen=True)
class BaselineStats:
    """Operational statistics reported by every baseline."""

    model_size_mb: float
    inference_time_ms: float


def records_from_manifest(
    manifest: str | Path | Iterable[ManifestRecord],
) -> list[ManifestRecord]:
    """Normalize a manifest path or record iterable."""
    if isinstance(manifest, (str, Path)):
        return read_manifest(manifest)
    return list(manifest)


def load_image(image: str | Path | np.ndarray) -> np.ndarray:
    """Load an RGB image from a path or normalize an array."""
    if isinstance(image, (str, Path)):
        value = _read_image(Path(image))
    else:
        value = np.asarray(image)
    if value.ndim == 2:
        value = np.repeat(value[..., None], 3, axis=2)
    if value.ndim != 3 or value.shape[2] != 3:
        raise ValueError("images must have shape (height, width, 3)")
    return value.astype(np.uint8, copy=False)


class Baseline(ABC):
    """Common fit/predict contract for all proposal comparison systems."""

    stats: BaselineStats

    @abstractmethod
    def fit(self, manifest_train: str | Path | Iterable[ManifestRecord]) -> Baseline:
        """Fit on the records in a training manifest."""

    @abstractmethod
    def predict_proba(self, images: Iterable[str | Path | np.ndarray]) -> np.ndarray:
        """Return forged probabilities in input order."""

    @property
    def model_size_mb(self) -> float:
        """Return serialized model size in megabytes."""
        return self.stats.model_size_mb

    @property
    def inference_time_ms(self) -> float:
        """Return average prediction latency in milliseconds per image."""
        return self.stats.inference_time_ms

    def _measure_prediction(
        self, images: list[str | Path | np.ndarray], predictor: Any
    ) -> np.ndarray:
        start = time.perf_counter()
        predictions = np.asarray(predictor(images), dtype=np.float64)
        elapsed = time.perf_counter() - start
        per_image = elapsed * 1000.0 / max(1, len(images))
        self.stats = BaselineStats(self.stats.model_size_mb, per_image)
        return predictions
