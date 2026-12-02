"""Document image loading, rectification, resizing, and illumination correction."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


@dataclass(frozen=True)
class PreprocessedImage:
    """Preserve the source image alongside the working representation."""

    original: np.ndarray
    working: np.ndarray
    document_detected: bool
    homography_applied: bool


def load_image(path: str | Path) -> np.ndarray:
    """Load an image as RGB while applying EXIF orientation metadata."""
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))


def detect_document(image: np.ndarray) -> tuple[np.ndarray | None, bool]:
    """Find the largest quadrilateral contour likely to be the document."""
    array = _as_rgb(image)
    gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area_limit = array.shape[0] * array.shape[1] * 0.2
    candidates = []
    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(polygon) == 4 and cv2.contourArea(polygon) > area_limit:
            candidates.append(polygon.reshape(4, 2).astype(np.float32))
    if not candidates:
        return None, False
    return max(candidates, key=cv2.contourArea), True


def perspective_correct(image: np.ndarray) -> tuple[np.ndarray, bool]:
    """Rectify the detected document, falling back to the full image."""
    array = _as_rgb(image)
    corners, detected = detect_document(array)
    if not detected or corners is None:
        return array.copy(), False
    ordered = _order_points(corners)
    width = max(np.linalg.norm(ordered[1] - ordered[0]), np.linalg.norm(ordered[2] - ordered[3]))
    height = max(np.linalg.norm(ordered[3] - ordered[0]), np.linalg.norm(ordered[2] - ordered[1]))
    target_width, target_height = max(1, int(width)), max(1, int(height))
    target = np.float32(
        [
            [0, 0],
            [target_width - 1, 0],
            [target_width - 1, target_height - 1],
            [0, target_height - 1],
        ]
    )
    matrix = cv2.getPerspectiveTransform(ordered, target)
    return cv2.warpPerspective(array, matrix, (target_width, target_height)), True


def illumination_normalize(image: np.ndarray) -> np.ndarray:
    """Remove smooth illumination variation while preserving colour channels."""
    array = _as_rgb(image)
    lab = cv2.cvtColor(array, cv2.COLOR_RGB2LAB)
    light = lab[:, :, 0]
    background = cv2.GaussianBlur(light, (0, 0), max(3.0, min(array.shape[:2]) / 12))
    corrected = cv2.divide(light, background, scale=128)
    lab[:, :, 0] = corrected
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def preprocess(
    image: np.ndarray,
    working_size: tuple[int, int] = (1024, 768),
) -> PreprocessedImage:
    """Prepare a document for analysis without modifying the original."""
    original = _as_rgb(image)
    corrected, detected = perspective_correct(original)
    width, height = working_size
    working = cv2.resize(corrected, (width, height), interpolation=cv2.INTER_AREA)
    return PreprocessedImage(original, illumination_normalize(working), detected, detected)


def _as_rgb(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError("image must have shape (height, width, 3 or 4)")
    return array[:, :, :3].astype(np.uint8, copy=True)


def _order_points(points: np.ndarray) -> np.ndarray:
    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).ravel()
    ordered[0], ordered[2] = points[np.argmin(sums)], points[np.argmax(sums)]
    ordered[1], ordered[3] = points[np.argmin(differences)], points[np.argmax(differences)]
    return ordered
