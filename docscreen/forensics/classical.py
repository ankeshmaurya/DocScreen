"""Classical image-forensics detectors with pixel-level localization."""

from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np

from docscreen.core.base import EvidenceModule, timed
from docscreen.core.schemas import ModuleResult, Region


def ela_map(image: np.ndarray, qualities: tuple[int, ...] = (55, 75, 90)) -> np.ndarray:
    """Estimate JPEG error-level inconsistency across several qualities."""
    array = _rgb(image)
    maps = []
    for quality in qualities:
        ok, encoded = cv2.imencode(".jpg", array, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            continue
        recompressed = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        difference = cv2.absdiff(array, recompressed).mean(axis=2)
        maps.append(_normalize(difference))
    return _mean_maps(maps, array.shape[:2])


def noise_residual_map(image: np.ndarray, block_size: int = 8) -> np.ndarray:
    """Find local variance anomalies in high-pass noise residuals."""
    gray = cv2.cvtColor(_rgb(image), cv2.COLOR_RGB2GRAY).astype(np.float32)
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.2)
    residual = gray - smooth
    local_mean = cv2.blur(residual, (block_size, block_size))
    local_second = cv2.blur(residual * residual, (block_size, block_size))
    variance = np.maximum(local_second - local_mean * local_mean, 0)
    return _normalize(variance)


def copy_move_map(image: np.ndarray) -> np.ndarray:
    """Localize repeated ORB features using geometric RANSAC verification."""
    array = _rgb(image)
    gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    detector = cv2.ORB_create(nfeatures=max(100, min(1500, gray.size // 10)))
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    result = np.zeros(gray.shape, dtype=np.float32)
    if descriptors is None or len(keypoints) < 6:
        return result
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = matcher.knnMatch(descriptors, descriptors, k=2)
    pairs = [
        match
        for match, second in matches
        if second is not None
        and match.distance < 0.7 * second.distance
        and abs(keypoints[match.queryIdx].pt[0] - keypoints[match.trainIdx].pt[0])
        + abs(keypoints[match.queryIdx].pt[1] - keypoints[match.trainIdx].pt[1])
        > 12
    ]
    if len(pairs) < 4:
        return result
    source = np.float32([keypoints[item.queryIdx].pt for item in pairs])
    target = np.float32([keypoints[item.trainIdx].pt for item in pairs])
    _, inliers = cv2.findHomography(source, target, cv2.RANSAC, 5.0)
    if inliers is None:
        return result
    for point in target[inliers.ravel().astype(bool)]:
        cv2.circle(result, tuple(np.round(point).astype(int)), 12, 1.0, -1)
    return cv2.GaussianBlur(result, (0, 0), 3)


def jpeg_blocking_map(image: np.ndarray, block_size: int = 8) -> np.ndarray:
    """Measure discontinuities along JPEG block boundaries."""
    gray = cv2.cvtColor(_rgb(image), cv2.COLOR_RGB2GRAY).astype(np.float32)
    horizontal = np.abs(np.diff(gray, axis=1))
    vertical = np.abs(np.diff(gray, axis=0))
    result = np.zeros(gray.shape, dtype=np.float32)
    for column in range(block_size, gray.shape[1], block_size):
        edge = horizontal[:, column - 1 : min(column + 1, horizontal.shape[1])].mean(axis=1)
        result[:, column - 1 : column + 1] = np.maximum(
            result[:, column - 1 : column + 1], edge[:, None]
        )
    for row in range(block_size, gray.shape[0], block_size):
        edge = vertical[row - 1 : min(row + 1, vertical.shape[0]), :].mean(axis=0)
        result[row - 1 : row + 1, :] = np.maximum(result[row - 1 : row + 1, :], edge[None, :])
    return _normalize(cv2.GaussianBlur(result, (0, 0), 1))


def discontinuity_map(image: np.ndarray) -> np.ndarray:
    """Highlight local colour and sharpness discontinuities."""
    array = _rgb(image).astype(np.float32)
    colour = np.linalg.norm(cv2.Sobel(array, cv2.CV_32F, 1, 0), axis=2)
    colour += np.linalg.norm(cv2.Sobel(array, cv2.CV_32F, 0, 1), axis=2)
    gray = cv2.cvtColor(array.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    sharpness = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    return _normalize(0.6 * colour + 0.4 * sharpness)


def analyze_classical(image: np.ndarray) -> ModuleResult:
    """Fuse classical forensic sub-maps and extract suspicious regions."""
    try:
        array = _rgb(image)
        maps = {
            "ela": ela_map(array),
            "noise_residual": noise_residual_map(array),
            "copy_move": copy_move_map(array),
            "jpeg_blocking": jpeg_blocking_map(array),
            "discontinuity": discontinuity_map(array),
        }
        heatmap = _normalize(
            0.25 * maps["ela"]
            + 0.2 * maps["noise_residual"]
            + 0.25 * maps["copy_move"]
            + 0.1 * maps["jpeg_blocking"]
            + 0.2 * maps["discontinuity"]
        )
        regions = _regions(heatmap)
        score = float(np.clip(np.quantile(heatmap, 0.99), 0.0, 1.0))
        reasons = [
            f"{name.replace('_', ' ')} inconsistency detected"
            for name, value in maps.items()
            if float(np.quantile(value, 0.99)) > 0.7
        ]
        return ModuleResult(
            "forensics",
            score,
            0.75,
            reasons=reasons,
            regions=regions,
            heatmap=heatmap,
            details={"submaps": {name: _summary(value) for name, value in maps.items()}},
        )
    except (TypeError, ValueError, cv2.error) as error:
        return ModuleResult(
            "forensics",
            0.0,
            0.0,
            available=False,
            reasons=[f"classical forensics unavailable: {error}"],
            details={"error_type": type(error).__name__},
        )


class ClassicalForensicsModule(EvidenceModule):
    """EvidenceModule adapter for classical forensic analysis."""

    name = "forensics"

    @timed
    def run(self, image: np.ndarray, context: Mapping[str, Any]) -> ModuleResult:
        """Analyze an image and return localized forensic evidence."""
        return analyze_classical(image)


def _rgb(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.size == 0 or array.ndim not in (2, 3):
        raise ValueError("image must be a non-empty 2D or 3D array")
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    if array.shape[2] < 3:
        raise ValueError("image must have at least three channels")
    return np.clip(array[:, :, :3], 0, 255).astype(np.uint8)


def _normalize(value: np.ndarray) -> np.ndarray:
    array = np.nan_to_num(value.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    minimum, maximum = float(array.min()), float(array.max())
    if maximum <= minimum:
        return np.zeros_like(array, dtype=np.float32)
    return (array - minimum) / (maximum - minimum)


def _mean_maps(maps: list[np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    return _normalize(np.mean(np.stack(maps), axis=0)) if maps else np.zeros(shape, np.float32)


def _summary(value: np.ndarray) -> dict[str, float]:
    return {"mean": float(value.mean()), "peak": float(value.max())}


def _regions(heatmap: np.ndarray, threshold: float = 0.65) -> list[Region]:
    binary = (heatmap >= threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    regions = []
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        if area < max(4, heatmap.size // 10000):
            continue
        score = float(heatmap[labels == index].mean())
        regions.append(
            Region(float(x), float(y), float(width), float(height), score, "forensic anomaly")
        )
    return sorted(regions, key=lambda region: region.score, reverse=True)[:20]
