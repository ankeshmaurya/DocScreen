"""Selectable fusion model strategies with missing-module support."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from docscreen.fusion.features import DEFAULT_MODULES, extract_features


class FusionModel:
    """Small common interface for fusion estimators."""

    strategy = "base"

    def fit(self, features: np.ndarray, labels: Sequence[int]) -> FusionModel:
        raise NotImplementedError

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class WeightedAverageFusion(FusionModel):
    """Validation-tuned weighted average over module score columns."""

    strategy = "weighted_average"

    def __init__(
        self,
        weights: Mapping[str, float] | None = None,
        module_names: Sequence[str] = DEFAULT_MODULES,
    ) -> None:
        self.weights = dict(weights or {})
        self.module_names = tuple(module_names)
        self.module_weights: np.ndarray | None = None

    def fit(self, features: np.ndarray, labels: Sequence[int]) -> WeightedAverageFusion:
        labels_array = np.asarray(labels, dtype=float)
        score_columns = np.arange(0, 3 * len(self.module_names), 3)
        if not len(score_columns):
            self.module_weights = np.ones(1)
            return self
        scores = features[:, score_columns]
        try:
            learned = np.linalg.lstsq(scores, labels_array, rcond=None)[0]
            learned = np.clip(learned, 0, None)
            self.module_weights = (
                learned / learned.sum()
                if learned.sum()
                else np.ones(len(score_columns)) / len(score_columns)
            )
        except np.linalg.LinAlgError:
            self.module_weights = np.ones(len(score_columns)) / len(score_columns)
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        score_columns = np.arange(0, 3 * len(self.module_names), 3)
        scores = features[:, score_columns]
        available = features[:, score_columns + 2]
        weights = self.module_weights
        if weights is None:
            weights = np.asarray(
                [self.weights.get(name, 1.0) for name in self.module_names], dtype=float
            )
            weights = weights / weights.sum()
        weighted = scores * available * weights[: scores.shape[1]]
        denominator = (available * weights[: scores.shape[1]]).sum(axis=1)
        return np.divide(
            weighted.sum(axis=1),
            denominator,
            out=np.zeros(features.shape[0]),
            where=denominator > 0,
        )


class LogisticRegressionFusion(FusionModel):
    """Logistic regression fusion, with a deterministic NumPy fallback."""

    strategy = "logistic_regression"

    def __init__(self, **kwargs: Any) -> None:
        self.model: Any = None
        self.random_state = int(kwargs.pop("random_state", 42))
        self.kwargs = kwargs
        self.weights: np.ndarray | None = None
        self.bias = 0.0

    def fit(self, features: np.ndarray, labels: Sequence[int]) -> LogisticRegressionFusion:
        try:
            from sklearn.linear_model import LogisticRegression

            self.model = LogisticRegression(
                random_state=self.random_state, max_iter=500, **self.kwargs
            )
            self.model.fit(features, labels)
        except (ImportError, ValueError):
            self.weights = np.zeros(features.shape[1])
            self.bias = 0.0
            for _ in range(300):
                logits = self.bias + features @ self.weights
                probabilities = _sigmoid(logits)
                error = probabilities - np.asarray(labels)
                self.bias -= 0.05 * float(error.mean())
                self.weights -= 0.05 * (features.T @ error / max(len(labels), 1))
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        if self.model is not None:
            return self.model.predict_proba(features)[:, 1]
        if self.weights is None:
            raise RuntimeError("fusion model has not been fitted")
        return _sigmoid(self.bias + features @ self.weights)


class LightGBMFusion(FusionModel):
    """LightGBM strategy with explicit fallback to logistic regression."""

    strategy = "lightgbm"

    def __init__(self, **kwargs: Any) -> None:
        self.model: Any = None
        self.random_state = int(kwargs.pop("random_state", 42))
        self.fallback = LogisticRegressionFusion(random_state=self.random_state)
        self.kwargs = kwargs

    def fit(self, features: np.ndarray, labels: Sequence[int]) -> LightGBMFusion:
        try:
            import lightgbm as lgb

            self.model = lgb.LGBMClassifier(
                random_state=self.random_state, verbosity=-1, **self.kwargs
            )
            self.model.fit(features, labels)
        except (ImportError, ValueError):
            self.fallback.fit(features, labels)
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        return (
            self.model.predict_proba(features)[:, 1]
            if self.model is not None
            else self.fallback.predict_proba(features)
        )

    def shap_values(self, features: np.ndarray) -> np.ndarray:
        """Return per-feature contributions, using SHAP or LightGBM's native fallback."""
        if self.model is None:
            if getattr(self.fallback, "model", None) is not None:
                coefficients = np.asarray(self.fallback.model.coef_, dtype=float)[0]
                return np.asarray(features, dtype=float) * coefficients
            if self.fallback.weights is None:
                raise RuntimeError("fusion model has not been fitted")
            return np.asarray(features, dtype=float) * self.fallback.weights
        try:
            import shap

            values = shap.TreeExplainer(self.model).shap_values(features)
            if isinstance(values, list):
                values = values[-1]
            return np.asarray(values, dtype=float)
        except (ImportError, AttributeError, TypeError, ValueError):
            contributions = self.model.predict(features, pred_contrib=True)
            return np.asarray(contributions, dtype=float)[:, :-1]


def create_fusion_model(strategy: str, **kwargs: Any) -> FusionModel:
    """Construct a configured fusion strategy."""
    strategies = {
        "weighted_average": WeightedAverageFusion,
        "logistic_regression": LogisticRegressionFusion,
        "lightgbm": LightGBMFusion,
    }
    try:
        return strategies[strategy.lower()](**kwargs)
    except KeyError as error:
        raise ValueError(f"unsupported fusion strategy: {strategy}") from error


def predict_from_modules(
    model: FusionModel,
    results: Sequence[Any],
    *,
    doc_type: str = "other",
) -> float:
    """Predict a probability directly from module results."""
    feature = extract_features(results, doc_type=doc_type)
    return float(model.predict_proba(feature.values[None, :])[0])


def _sigmoid(value: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(value, -40, 40)))
