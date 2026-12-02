"""The proposed full multimodal pipeline baseline."""

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from docscreen.baselines.base import Baseline, BaselineStats, load_image
from docscreen.core.screening import screen_document
from docscreen.ocr.engine import OCRResult, StaticOCREngine


class ProposedBaseline(Baseline):
    """Run the complete existing multimodal screening pipeline."""

    def __init__(
        self,
        document_type: str = "unknown",
        disabled_modules: set[str] | None = None,
    ) -> None:
        self.document_type = document_type
        self.disabled_modules = disabled_modules or set()
        self.ocr_engine = None
        try:
            import easyocr  # noqa: F401
        except ImportError:
            self.ocr_engine = StaticOCREngine(OCRResult("", 0.0, ()))
        self.stats = BaselineStats(0.0, 0.0)

    def fit(self, manifest_train: str | Path | Iterable[object]) -> "ProposedBaseline":
        del manifest_train
        return self

    def predict_proba(self, images: Iterable[str | Path | np.ndarray]) -> np.ndarray:
        values = list(images)
        import time

        start = time.perf_counter()
        scores = [
            screen_document(
                load_image(image),
                document_type=self.document_type,
                ocr_engine=self.ocr_engine,
                enabled_modules=(
                    None
                    if not self.disabled_modules
                    else {
                        "quality",
                        "ocr",
                        "forensics",
                        "layout",
                        "codes",
                        "face",
                        "metadata",
                        "presentation",
                    }
                    - self.disabled_modules
                ),
            ).risk_score
            for image in values
        ]
        elapsed = time.perf_counter() - start
        self.stats = BaselineStats(0.0, elapsed * 1000 / max(1, len(values)))
        return np.asarray(scores, dtype=np.float64)
