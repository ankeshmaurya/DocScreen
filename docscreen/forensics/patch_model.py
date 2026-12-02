"""Learned patch-level tamper detector with pixel-level localization.

A lightweight, CPU-only alternative to deep forensic networks. Hand-crafted local
statistics (noise residual, recompression error, gradient and sharpness) are measured
at several scales around each grid point, including how each patch differs from its
surroundings, and a LightGBM classifier turns them into a tamper probability. The
probability grid becomes a heat map; its strongest patches become the image score.

The model is trained on synthetic documents (see scripts/train_patch_forensics.py).
Its accuracy on real captured documents is NOT established by that training.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from docscreen.core.base import EvidenceModule, timed
from docscreen.core.schemas import EvidenceStatus, ModuleResult, Region

logger = logging.getLogger(__name__)

WORK_SIDE = 640
STRIDE = 12
PATCH = 24
CONTEXT = 96
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "weights" / "patch_forensics"


def _rgb(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    return np.clip(array[:, :, :3], 0, 255).astype(np.uint8)


def _box(value: np.ndarray, size: int) -> np.ndarray:
    return cv2.boxFilter(value, -1, (size, size), borderType=cv2.BORDER_REFLECT)


def _jpeg_error(rgb: np.ndarray, quality: int) -> np.ndarray:
    ok, encoded = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return np.zeros(rgb.shape[:2], np.float32)
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return cv2.absdiff(rgb, decoded).astype(np.float32).mean(axis=2)


def working_image(image: np.ndarray) -> np.ndarray:
    """Resize so the longest side is WORK_SIDE pixels (never enlarge)."""
    rgb = _rgb(image)
    longest = max(rgb.shape[:2])
    if longest <= WORK_SIDE:
        return rgb
    scale = WORK_SIDE / longest
    return cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def feature_names() -> list[str]:
    """Return the ordered feature names."""
    maps = ["noise_abs", "noise_sq", "grad", "lap", "ela75", "ela90", "chroma"]
    names = []
    for name in maps:
        names += [f"{name}_p", f"{name}_s", f"{name}_ctx", f"{name}_diff", f"{name}_ratio"]
    names += ["r", "g", "b", "gray_std", "noise_std_ratio"]
    return names


def grid_points(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return y and x grid coordinates for a working image shape."""
    half = PATCH // 2
    ys = np.arange(half, shape[0] - half + 1, STRIDE)
    xs = np.arange(half, shape[1] - half + 1, STRIDE)
    return ys, xs


def extract_features(image: np.ndarray) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
    """Return (features [n, d], grid shape, working image shape)."""
    rgb = working_image(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    residual = gray - cv2.GaussianBlur(gray, (0, 0), 1.0)
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    chroma = np.abs(ycc[:, :, 1] - cv2.GaussianBlur(ycc[:, :, 1], (0, 0), 1.0)) + np.abs(
        ycc[:, :, 2] - cv2.GaussianBlur(ycc[:, :, 2], (0, 0), 1.0)
    )
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    maps = [
        np.abs(residual),
        residual * residual,
        grad,
        np.abs(cv2.Laplacian(gray, cv2.CV_32F)),
        _jpeg_error(rgb, 75),
        _jpeg_error(rgb, 90),
        chroma,
    ]
    ys, xs = grid_points(rgb.shape[:2])
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    columns: list[np.ndarray] = []
    eps = 1e-3
    for value in maps:
        patch = _box(value, PATCH)[yy, xx]
        small = _box(value, PATCH // 3)[yy, xx]
        context = _box(value, CONTEXT)[yy, xx]
        columns += [patch, small, context, patch - context, np.log((patch + eps) / (context + eps))]
    for channel in range(3):
        columns.append(_box(rgb[:, :, channel].astype(np.float32), PATCH)[yy, xx])
    mean = _box(gray, PATCH)
    gray_std = np.sqrt(np.maximum(_box(gray * gray, PATCH) - mean * mean, 0))[yy, xx]
    columns.append(gray_std)
    noise_local = np.sqrt(np.maximum(_box(residual * residual, PATCH), 0))[yy, xx]
    noise_context = np.sqrt(np.maximum(_box(residual * residual, CONTEXT), 0))[yy, xx]
    columns.append(np.log((noise_local + eps) / (noise_context + eps)))
    features = np.stack([column.reshape(-1) for column in columns], axis=1).astype(np.float32)
    return features, (len(ys), len(xs)), rgb.shape[:2]


def grid_labels(mask: np.ndarray, work_shape: tuple[int, int]) -> np.ndarray:
    """Fraction of each grid patch covered by the ground-truth tamper mask."""
    resized = cv2.resize(
        (np.asarray(mask) > 0).astype(np.float32),
        (work_shape[1], work_shape[0]),
        interpolation=cv2.INTER_AREA,
    )
    ys, xs = grid_points(work_shape)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return _box(resized, PATCH)[yy, xx].reshape(-1)


def image_score_from_grid(
    probabilities: np.ndarray, grid_shape: tuple[int, int] | None = None
) -> float:
    """Summarise a patch probability grid with the mean of its strongest patches.

    ``grid_shape`` is accepted for API symmetry and ignored: spatial smoothing before
    pooling was tried and measured worse than plain top-patch pooling.
    """
    flat = np.sort(np.asarray(probabilities, dtype=np.float32).reshape(-1))[::-1]
    top = max(6, int(0.01 * flat.size))
    return float(flat[:top].mean())


@dataclass
class PatchModelMeta:
    """Calibration and provenance stored next to the model file."""

    platt_a: float = 8.0
    platt_b: float = -4.0
    region_threshold: float = 0.5
    trained_on: str = "unspecified"
    metrics: dict[str, Any] | None = None
    training_group_ids: list[str] | None = None
    training_seeds: list[int] | None = None
    seed: int | None = None


class PatchForensics:
    """Loads a trained LightGBM patch classifier and scores images."""

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR) -> None:
        import lightgbm as lgb

        directory = Path(model_dir)
        self.booster = lgb.Booster(model_file=str(directory / "model.txt"))
        meta_path = directory / "meta.json"
        raw = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.meta = PatchModelMeta(**{k: v for k, v in raw.items() if k in PatchModelMeta.__annotations__})

    def patch_probabilities(self, image: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        """Return the probability grid and the working image shape."""
        features, grid, work_shape = extract_features(image)
        probabilities = np.asarray(self.booster.predict(features), dtype=np.float32)
        return probabilities.reshape(grid), work_shape

    def calibrate(self, raw_score: float) -> float:
        """Map the raw top-patch score to a probability using stored Platt parameters."""
        z = self.meta.platt_a * raw_score + self.meta.platt_b
        return float(1.0 / (1.0 + np.exp(-z)))

    def analyze(self, image: np.ndarray) -> dict[str, Any]:
        """Score one image and return heat map, regions, and raw/calibrated scores."""
        grid_prob, work_shape = self.patch_probabilities(image)
        if grid_prob.size == 0:
            raise ValueError("image is too small for forensic analysis")
        raw = image_score_from_grid(grid_prob)
        height, width = np.asarray(image).shape[:2]
        heat = cv2.resize(grid_prob, (width, height), interpolation=cv2.INTER_CUBIC)
        heat = np.clip(cv2.GaussianBlur(heat, (0, 0), max(2.0, min(height, width) / 80)), 0, 1)
        return {
            "raw_score": raw,
            "score": self.calibrate(raw),
            "heatmap": heat,
            "grid": grid_prob,
            "regions": regions_from_heat(heat, self.meta.region_threshold),
        }


def regions_from_heat(heat: np.ndarray, threshold: float) -> list[Region]:
    """Extract connected suspicious areas from a probability heat map."""
    binary = (heat >= threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    minimum = max(60, heat.size // 2500)
    regions = []
    for index in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[index])
        if area < minimum:
            continue
        score = float(heat[labels == index].mean())
        regions.append(Region(float(x), float(y), float(w), float(h), min(1.0, score), "tampering suspected"))
    return sorted(regions, key=lambda region: region.score, reverse=True)[:6]


class PatchForensicsModule(EvidenceModule):
    """Evidence module wrapping the learned patch detector."""

    name = "forensics"

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR) -> None:
        self.model_dir = Path(model_dir)
        self._detector: PatchForensics | None = None

    def available(self) -> bool:
        """Whether trained weights and LightGBM are present."""
        if not (self.model_dir / "model.txt").exists():
            return False
        try:
            import lightgbm  # noqa: F401
        except ImportError:
            return False
        return True

    @timed
    def run(self, image: np.ndarray, context: Mapping[str, Any]) -> ModuleResult:
        """Return a calibrated tamper score with localized evidence."""
        if not self.available():
            return ModuleResult(
                self.name,
                None,
                0.0,
                available=False,
                evidence_status=EvidenceStatus.NOT_RUN,
                reasons=[
                    "Forensic detector weights are missing; run "
                    "`python scripts/train_patch_forensics.py` to create them"
                ],
            )
        if self._detector is None:
            self._detector = PatchForensics(self.model_dir)
        result = self._detector.analyze(image)
        score = float(np.clip(result["score"], 0.0, 1.0))
        reasons = []
        if score >= 0.5 and result["regions"]:
            reasons.append(
                f"{len(result['regions'])} image area(s) show local statistics that differ "
                "from the rest of the document"
            )
        return ModuleResult(
            self.name,
            score,
            0.7,
            reasons=reasons,
            regions=result["regions"],
            heatmap=result["heatmap"],
            details={
                "raw_score": result["raw_score"],
                "detector": "patch-lightgbm",
                "trained_on": self._detector.meta.trained_on,
                "training_group_ids": self._detector.meta.training_group_ids,
                "training_seeds": self._detector.meta.training_seeds,
                "seed": self._detector.meta.seed,
                "note": "Trained on synthetic documents; real-capture accuracy is unproven.",
            },
        )
