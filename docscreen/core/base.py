"""Base class and execution helpers for evidence modules."""

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from functools import wraps
from time import perf_counter
from typing import Any, TypeVar

import numpy as np

from docscreen.core.schemas import ModuleResult

logger = logging.getLogger(__name__)
F = TypeVar("F", bound=Callable[..., ModuleResult])


def timed(func: F) -> F:
    """Add execution time in milliseconds to a result's details."""

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> ModuleResult:
        start = perf_counter()
        result = func(*args, **kwargs)
        details = dict(result.details)
        details["duration_ms"] = round((perf_counter() - start) * 1000, 3)
        return ModuleResult(
            result.name,
            result.score,
            result.confidence,
            result.available,
            result.reasons,
            result.regions,
            result.heatmap,
            details,
            evidence_status=result.evidence_status,
        )

    return wrapper  # type: ignore[return-value]


def safe_run(
    module: "EvidenceModule", image: np.ndarray, context: Mapping[str, Any]
) -> ModuleResult:
    """Run a module and convert failures into explicit unavailable evidence."""
    try:
        return module.run(image, context)
    except Exception as error:
        logger.exception("Evidence module %s failed", module.name)
        return ModuleResult(
            module.name,
            0.0,
            0.0,
            available=False,
            reasons=[f"module failed: {error}"],
            details={"error_type": type(error).__name__},
        )


class EvidenceModule(ABC):
    """Abstract interface implemented by every evidence module."""

    name: str
    requires: tuple[str, ...] = ()

    @abstractmethod
    def run(self, image: np.ndarray, context: Mapping[str, Any]) -> ModuleResult:
        """Return evidence for an image and prior module context."""
