"""Baseline systems used in the proposal comparison."""

from docscreen.baselines.base import Baseline, BaselineStats
from docscreen.baselines.proposed import ProposedBaseline
from docscreen.baselines.rules import OCRRulesBaseline
from docscreen.baselines.vision import MobileNetClassifier, ResNetClassifier, VisionClassifier

ResNet50Baseline = ResNetClassifier
MobileNetV2Baseline = MobileNetClassifier
OCRRules = OCRRulesBaseline
Proposed = ProposedBaseline

__all__ = [
    "Baseline",
    "BaselineStats",
    "MobileNetClassifier",
    "MobileNetV2Baseline",
    "OCRRules",
    "OCRRulesBaseline",
    "Proposed",
    "ProposedBaseline",
    "ResNetClassifier",
    "ResNet50Baseline",
    "VisionClassifier",
]
