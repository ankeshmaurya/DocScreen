"""Pre- and post-processing that makes OCR work on small or low-resolution captures."""

from __future__ import annotations

import cv2
import numpy as np

from docscreen.ocr.engine import OCRDetection, OCRResult

TARGET_LONG_SIDE = 1600
MAX_SCALE = 4.0


def upscale_for_ocr(
    image: np.ndarray, target_long_side: int = TARGET_LONG_SIDE, max_scale: float = MAX_SCALE
) -> tuple[np.ndarray, float]:
    """Enlarge small images so printed characters are large enough to read.

    Returns the prepared image and the scale factor that was applied (1.0 when the
    image is already large enough). Enlarging cannot add detail that was never captured,
    but OCR engines read far more text from a 4x enlarged 190 px card than from the original.
    """
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest >= target_long_side * 0.75:
        return image, 1.0
    scale = min(max_scale, target_long_side / longest)
    enlarged = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    blurred = cv2.GaussianBlur(enlarged, (0, 0), 1.2)
    sharpened = cv2.addWeighted(enlarged, 1.6, blurred, -0.6, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8), float(scale)


def rescale_result(result: OCRResult, scale: float) -> OCRResult:
    """Map OCR boxes from the enlarged image back to the original image coordinates."""
    if scale == 1.0:
        return result
    detections = tuple(
        OCRDetection(
            item.text,
            item.confidence,
            tuple((x / scale, y / scale) for x, y in item.box),
        )
        for item in result.detections
    )
    return OCRResult(result.text, result.confidence, detections)
