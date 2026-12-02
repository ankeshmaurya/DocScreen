"""EvidenceModule implementation for document image quality."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from docscreen.core.base import EvidenceModule, timed
from docscreen.core.schemas import ModuleResult
from docscreen.quality.metrics import (
    blur_score,
    glare_score,
    low_resolution_score,
    photocopy_score,
    screen_recapture_score,
)


class QualityResult:
    """Serializable quality metric bundle."""

    def __init__(
        self,
        blur: float,
        glare: float,
        low_resolution: float,
        photocopy: float,
        screen_recapture: float,
        overall: float,
        recapture_needed: bool,
    ) -> None:
        self.blur = blur
        self.glare = glare
        self.low_resolution = low_resolution
        self.photocopy = photocopy
        self.screen_recapture = screen_recapture
        self.overall = overall
        self.recapture_needed = recapture_needed

    def to_dict(self) -> dict[str, float | bool]:
        """Return JSON-compatible metrics."""
        return self.__dict__.copy()


class QualityModule(EvidenceModule):
    """Assess whether an image is usable before judging authenticity."""

    name = "quality"

    @timed
    def run(self, image: np.ndarray, context: Mapping[str, Any]) -> ModuleResult:
        """Compute quality metrics and explicitly route unusable captures."""
        thresholds = context.get("quality_thresholds", {})
        values = {
            "blur": blur_score(image),
            "glare": glare_score(image),
            "low_resolution": low_resolution_score(
                image, int(thresholds.get("minimum_resolution", 400))
            ),
            "photocopy": photocopy_score(image),
            "screen_recapture": screen_recapture_score(image),
        }
        # Retake decisions use only metrics that were validated to separate clean from
        # degraded captures. Photocopy and screen-recapture heuristics are experimental:
        # they are reported but never trigger a retake on their own.
        blur_limit = float(thresholds.get("blur_score", 0.8))
        glare_limit = float(thresholds.get("glare_score", 0.15))
        resolution_limit = float(thresholds.get("low_resolution_score", 0.5))
        overall = float(
            max(
                values["blur"] / blur_limit,
                values["glare"] / glare_limit,
                values["low_resolution"] / resolution_limit,
            )
        )
        overall = float(np.clip(overall / 2.0, 0.0, 1.0))
        recapture = (
            values["blur"] >= blur_limit
            or values["glare"] >= glare_limit
            or values["low_resolution"] >= resolution_limit
        )
        quality = QualityResult(**values, overall=overall, recapture_needed=recapture)
        labels = {
            "blur": ("image is too blurry", blur_limit),
            "glare": ("glare hides part of the document", glare_limit),
            "low_resolution": ("resolution is too low", resolution_limit),
        }
        reasons = [text for name, (text, limit) in labels.items() if values[name] >= limit]
        return ModuleResult(
            self.name,
            0.0 if recapture else overall,
            0.9 if not recapture else 0.95,
            reasons=reasons,
            details={
                "quality_result": quality.to_dict(),
                "experimental_metrics": ["photocopy", "screen_recapture"],
                "recommendation": "RECAPTURE_NEEDED" if recapture else "CONTINUE",
            },
            heatmap=np.full((1, 1), overall, dtype=np.float64),
        )


def assess_quality(image: np.ndarray) -> ModuleResult:
    """Compatibility function for direct quality assessment."""
    return QualityModule().run(image, {})
