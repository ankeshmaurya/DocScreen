"""Optional pretrained model registry and lazy-loading utilities."""

from docscreen.models_hub.base import PretrainedEvidenceModule
from docscreen.models_hub.registry import MODEL_REGISTRY, ModelSpec

__all__ = ["MODEL_REGISTRY", "ModelSpec", "PretrainedEvidenceModule"]
