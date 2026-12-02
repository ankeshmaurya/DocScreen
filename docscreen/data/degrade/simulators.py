"""Severity-controlled capture degradation functions."""

import cv2
import numpy as np


def _image(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    return array.astype(np.uint8, copy=True)


def _severity(severity: float) -> float:
    if not 0.0 <= severity <= 1.0:
        raise ValueError("severity must be between 0 and 1")
    return severity


def motion_blur(image: np.ndarray, severity: float = 0.5) -> np.ndarray:
    """Apply horizontal motion blur."""
    size = max(1, int(1 + _severity(severity) * 20))
    kernel = np.zeros((1, size), np.float32)
    kernel[:] = 1 / size
    return cv2.filter2D(_image(image), -1, kernel)


def defocus_blur(image: np.ndarray, severity: float = 0.5) -> np.ndarray:
    """Apply circular-style Gaussian defocus blur."""
    sigma = 0.2 + _severity(severity) * 5
    return cv2.GaussianBlur(_image(image), (0, 0), sigma)


def glare(image: np.ndarray, severity: float = 0.5) -> np.ndarray:
    """Overlay a soft diagonal glare gradient."""
    level = _severity(severity)
    array = _image(image).astype(np.float32)
    gradient = np.linspace(0, 1, array.shape[1], dtype=np.float32)[None, :, None]
    return np.clip(array + gradient * level * 180, 0, 255).astype(np.uint8)


def perspective_warp(image: np.ndarray, severity: float = 0.5) -> np.ndarray:
    """Apply a perspective displacement proportional to severity."""
    level = _severity(severity)
    array = _image(image)
    height, width = array.shape[:2]
    offset = level * min(height, width) * 0.15
    source = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    target = np.float32(
        [[offset, 0], [width - offset, offset], [width, height - offset], [0, height]]
    )
    matrix = cv2.getPerspectiveTransform(source, target)
    return cv2.warpPerspective(array, matrix, (width, height))


def jpeg_recompression(image: np.ndarray, severity: float = 0.5) -> np.ndarray:
    """Apply repeated JPEG compression with severity-controlled quality."""
    quality = max(5, int(95 - _severity(severity) * 85))
    result = _image(image)
    for _ in range(1 + int(_severity(severity) * 3)):
        success, encoded = cv2.imencode(".jpg", result, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not success:
            raise RuntimeError("JPEG encoding failed")
        result = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return result


def photocopy(image: np.ndarray, severity: float = 0.5, seed: int = 42) -> np.ndarray:
    """Simulate greyscale thresholding and photocopier noise."""
    level = _severity(severity)
    gray = cv2.cvtColor(_image(image), cv2.COLOR_RGB2GRAY)
    threshold = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, level * 25, threshold.shape)
    result = np.clip(threshold.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return np.repeat(result[..., None], 3, axis=2)


def screen_capture(image: np.ndarray, severity: float = 0.5) -> np.ndarray:
    """Add a moire-like sinusoidal pattern and pixel grid."""
    level = _severity(severity)
    output = _image(image).astype(np.float32)
    y, x = np.indices(output.shape[:2])
    pattern = (np.sin(x * (0.15 + level)) + np.sin(y * (0.11 + level))) * level * 8
    grid = ((x % 3 == 0) | (y % 3 == 0)).astype(np.float32) * level * 12
    return np.clip(output + (pattern + grid)[..., None], 0, 255).astype(np.uint8)


def printed_rephotographed(image: np.ndarray, severity: float = 0.5, seed: int = 42) -> np.ndarray:
    """Add paper texture and a smooth lighting gradient."""
    level = _severity(severity)
    output = _image(image).astype(np.float32)
    rng = np.random.default_rng(seed)
    texture = rng.normal(0, level * 10, output.shape[:2])
    gradient = np.linspace(-level * 35, level * 35, output.shape[1], dtype=np.float32)[None, :]
    return np.clip(output + (texture + gradient)[..., None], 0, 255).astype(np.uint8)
