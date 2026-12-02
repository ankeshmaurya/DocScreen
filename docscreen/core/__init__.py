"""Shared schemas and orchestration."""

from docscreen.core.base import EvidenceModule, safe_run, timed
from docscreen.core.pipeline import EvidencePipeline
from docscreen.core.reproducibility import set_seed
from docscreen.core.schemas import DocType, ModuleResult, Region, ScreeningReport, Verdict

__all__ = [
    "DocType",
    "EvidenceModule",
    "EvidencePipeline",
    "ModuleResult",
    "Region",
    "ScreeningReport",
    "Verdict",
    "safe_run",
    "set_seed",
    "timed",
]


def __getattr__(name: str) -> object:
    """Load the orchestration entry point lazily to avoid package cycles."""
    if name == "screen_document":
        from docscreen.core.screening import screen_document

        return screen_document
    raise AttributeError(name)
