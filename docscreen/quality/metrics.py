"""Image quality metrics used by the quality evidence module."""

import cv2
import numpy as np


def blur_score(image: np.ndarray) -> float:
    """Return normalized blur suspicion from variance of Laplacian."""
    gray = cv2.cvtColor(_rgb(image), cv2.COLOR_RGB2GRAY)
    variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return float(np.clip(1.0 - variance / 250.0, 0.0, 1.0))


def glare_score(image: np.ndarray) -> float:
    """Return the share of the image covered by glare hotspots.

    A hotspot is a bright, low-saturation blob that is clearly brighter than the
    document's own background (median brightness), so naturally white or pale
    cards are not mistaken for glare.
    """
    array = _rgb(image)
    hsv = cv2.cvtColor(array, cv2.COLOR_RGB2HSV)
    value = hsv[:, :, 2].astype(np.float32)
    background = float(np.median(value))
    hotspot = ((value >= max(250.0, background + 8.0)) & (hsv[:, :, 1] < 70)).astype(np.uint8)
    hotspot = cv2.morphologyEx(hotspot, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    return float(hotspot.mean())


def low_resolution_score(image: np.ndarray, minimum_pixels: int = 400) -> float:
    """Return low-resolution suspicion based on the shortest image edge."""
    return float(np.clip(1.0 - min(image.shape[:2]) / minimum_pixels, 0.0, 1.0))


def photocopy_score(image: np.ndarray) -> float:
    """Estimate photocopy likelihood from saturation and grayscale histogram shape."""
    array = _rgb(image)
    hsv = cv2.cvtColor(array, cv2.COLOR_RGB2HSV)
    low_saturation = float(np.mean(hsv[:, :, 1] < 25))
    gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    histogram = cv2.calcHist([gray], [0], None, [32], [0, 256])
    histogram = histogram / max(float(histogram.sum()), 1.0)
    concentrated = float(histogram.max())
    return float(np.clip(0.65 * low_saturation + 0.35 * concentrated, 0.0, 1.0))


def screen_recapture_score(image: np.ndarray) -> float:
    """Estimate screen recapture likelihood from periodic FFT peaks."""
    gray = cv2.cvtColor(_rgb(image), cv2.COLOR_RGB2GRAY).astype(np.float32)
    spectrum = np.fft.fftshift(np.abs(np.fft.fft2(gray - gray.mean())))
    height, width = spectrum.shape
    spectrum[height // 2 - 3 : height // 2 + 4, width // 2 - 3 : width // 2 + 4] = 0
    peak = float(spectrum.max())
    baseline = float(np.median(spectrum) + 1e-6)
    return float(np.clip((peak / baseline - 5.0) / 40.0, 0.0, 1.0))


def _rgb(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 2:
        return np.repeat(array[..., None], 3, axis=2).astype(np.uint8)
    return array[:, :, :3].astype(np.uint8)
