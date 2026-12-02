"""Shared CPU-only demo screening workflow.

This wraps the single real screening pipeline. It does not fabricate OCR text or
build layout templates from the image being tested: if OCR is unavailable the OCR
module is reported as "not run" and evidence coverage drops accordingly.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from docscreen.core.config import load_config
from docscreen.core.schemas import DocType, ScreeningReport
from docscreen.core.screening import screen_document
from docscreen.ocr.engine import create_ocr_engine
from docscreen.preprocessing.pipeline import perspective_correct


def run_demo_pipeline(
    image: np.ndarray,
    *,
    doc_type: DocType = DocType.PAN,
    context: Mapping[str, Any] | None = None,
) -> tuple[ScreeningReport, np.ndarray, np.ndarray, dict[str, Any]]:
    """Preprocess an image and run the real screening pipeline on it."""
    options = dict(context or {})
    # Same geometric-only correction as the API; illumination normalisation would change
    # the pixel statistics the forensic detector relies on.
    working, _ = perspective_correct(image)
    engine = options.get("ocr_engine")
    if engine is None:
        try:
            engine = create_ocr_engine(load_config())
        except Exception:  # OCR is optional; the module will report not_run.
            engine = None
    report = screen_document(
        working,
        document_type=doc_type.value,
        ocr_engine=engine,
        quality_image=working,
    )
    return report, image, working, options
