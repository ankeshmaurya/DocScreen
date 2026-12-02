"""Probability calibration and evidence confidence estimation."""

from __future__ import annotations

from typing import Any

import numpy as np

from docscreen.core.config import load_config
from docscreen.core.schemas import EvidenceStatus


class ProbabilityCalibrator:
    """Isotonic or Platt probability calibration with a small fallback."""

    def __init__(self, method: str = "platt", random_state: int = 42) -> None:
        self.method = method
        self.random_state = random_state
        self.model: Any = None
        self.a = 1.0
        self.b = 0.0

    def fit(self, probabilities: np.ndarray, labels: np.ndarray) -> ProbabilityCalibrator:
        probabilities = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
        labels = np.asarray(labels, dtype=int)
        try:
            if self.method == "isotonic":
                from sklearn.isotonic import IsotonicRegression

                self.model = IsotonicRegression(out_of_bounds="clip").fit(probabilities, labels)
            else:
                from sklearn.linear_model import LogisticRegression

                logits = np.log(probabilities / (1 - probabilities)).reshape(-1, 1)
                self.model = LogisticRegression(random_state=self.random_state).fit(
                    logits, labels
                )
        except (ImportError, ValueError):
            self.a = 1.0
            self.b = 0.0
        return self

    def predict(self, probabilities: np.ndarray | float) -> np.ndarray:
        """Transform uncalibrated probabilities."""
        values = np.asarray(probabilities, dtype=float)
        if self.model is not None:
            if self.method == "isotonic":
                return np.asarray(self.model.predict(values))
            logits = np.log(np.clip(values, 1e-6, 1 - 1e-6) / np.clip(1 - values, 1e-6, 1))
            return self.model.predict_proba(logits.reshape(-1, 1))[:, 1]
        return 1 / (
            1
            + np.exp(
                -(
                    self.a * np.log(np.clip(values, 1e-6, 1 - 1e-6) / np.clip(1 - values, 1e-6, 1))
                    + self.b
                )
            )
        )


def estimate_confidence(results: list[Any], probability: float) -> float:
    """Combine module agreement, availability, and quality usability."""
    available = [
        item
        for item in results
        if item.evidence_status is EvidenceStatus.RAN and item.score is not None
    ]
    scores = np.asarray([item.score for item in available], dtype=float)
    agreement = 1.0 - min(1.0, float(np.std(scores)) * 2) if len(scores) > 1 else 0.35
    weights = load_config().fusion.get("weights", {})
    total_weight = sum(float(value) for value in weights.values())
    coverage = (
        sum(float(weights.get(item.name, 0.0)) for item in available) / total_weight
        if total_weight
        else len(available) / max(1, len(results))
    )
    quality = next((item for item in results if item.name == "quality"), None)
    quality_factor = 1.0 - float(quality.score) if quality and quality.score is not None else 0.5
    calibration_certainty = 1.0 - 2.0 * min(float(probability), 1.0 - float(probability))
    return float(
        np.clip(
            0.4 * agreement
            + 0.3 * coverage
            + 0.2 * quality_factor
            + 0.1 * calibration_certainty,
            0,
            1,
        )
        * coverage
    )
