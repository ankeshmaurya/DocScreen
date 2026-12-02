"""OCR-plus-rules-only baseline entry point."""

from pathlib import Path

import numpy as np

from docscreen.ocr.engine import EasyOCREngine, OCREngine
from docscreen.ocr.module import assess_ocr


def run_ocr_rules_baseline(
    image: np.ndarray | str | Path,
    engine: OCREngine | None = None,
) -> dict[str, object]:
    """Run only OCR and deterministic field rules, returning a serializable result."""
    if not isinstance(image, np.ndarray):
        from docscreen.preprocessing import load_image

        image = load_image(image)
    result = assess_ocr(image, engine or EasyOCREngine())
    return result.to_dict()
