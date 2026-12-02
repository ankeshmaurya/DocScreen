"""OCR-plus-validation baseline."""

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from docscreen.baselines.base import Baseline, BaselineStats, load_image
from docscreen.ocr.engine import OCRResult, StaticOCREngine
from docscreen.ocr.module import OCRModule


class OCRRulesBaseline(Baseline):
    """Use only the Phase 5 OCR and field validators, without image models."""

    def __init__(self, engine: object | None = None) -> None:
        if engine is None:
            try:
                import easyocr  # noqa: F401
            except ImportError:
                engine = StaticOCREngine(OCRResult("", 0.0, ()))
        self.module = OCRModule(engine)  # type: ignore[arg-type]
        self.stats = BaselineStats(0.0, 0.0)

    def fit(self, manifest_train: str | Path | Iterable[object]) -> "OCRRulesBaseline":
        del manifest_train
        return self

    def predict_proba(self, images: Iterable[str | Path | np.ndarray]) -> np.ndarray:
        values = list(images)
        start = __import__("time").perf_counter()
        scores = [self.module.run(load_image(image), {}).score for image in values]
        elapsed = __import__("time").perf_counter() - start
        self.stats = BaselineStats(0.0, elapsed * 1000 / max(1, len(values)))
        return np.asarray(scores, dtype=np.float64)
