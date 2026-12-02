"""Multimodal evidence fusion."""

from docscreen.core.pipeline import fuse_results
from docscreen.fusion.calibration import ProbabilityCalibrator, estimate_confidence
from docscreen.fusion.features import (
    DEFAULT_MODULES,
    LEGACY_MODULES,
    PRETRAINED_MODULES,
    FeatureVector,
    extract_features,
    feature_matrix,
    modules_without,
)
from docscreen.fusion.models import (
    LightGBMFusion,
    LogisticRegressionFusion,
    WeightedAverageFusion,
    create_fusion_model,
)
from docscreen.fusion.risk import risk_report
from docscreen.fusion.simple import demo_weights, fuse_modules, module_scores

__all__ = [
    "FeatureVector",
    "DEFAULT_MODULES",
    "LEGACY_MODULES",
    "PRETRAINED_MODULES",
    "LightGBMFusion",
    "LogisticRegressionFusion",
    "ProbabilityCalibrator",
    "WeightedAverageFusion",
    "create_fusion_model",
    "demo_weights",
    "estimate_confidence",
    "extract_features",
    "feature_matrix",
    "modules_without",
    "fuse_modules",
    "fuse_results",
    "module_scores",
    "risk_report",
]
