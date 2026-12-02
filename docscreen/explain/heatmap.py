"""Merge evidence heatmaps and suspicious regions into a readable overlay."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import cv2
import numpy as np

from docscreen.core.schemas import ModuleResult, Region


@dataclass(frozen=True)
class HeatmapOverlay:
    """Rendered evidence overlay and the regions drawn on it."""

    heatmap: np.ndarray
    image: np.ndarray
    regions: tuple[Region, ...]


def merge_heatmaps(
    image: np.ndarray,
    results: Iterable[ModuleResult],
    *,
    modules: tuple[str, ...] = ("forensics", "layout", "face", "ocr"),
) -> np.ndarray:
    """Resize and merge available forensic, layout, face, and field heatmaps."""
    shape = np.asarray(image).shape[:2]
    maps: list[np.ndarray] = []
    for result in results:
        if result.name not in modules or not result.available or result.heatmap is None:
            continue
        value = np.asarray(result.heatmap, dtype=np.float32)
        if value.size == 1:
            value = np.full(shape, float(value.ravel()[0]), dtype=np.float32)
        else:
            value = cv2.resize(value, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
        maps.append(np.clip(value, 0.0, 1.0))
    return np.max(np.stack(maps), axis=0) if maps else np.zeros(shape, dtype=np.float32)


def render_overlay(
    image: np.ndarray,
    results: Iterable[ModuleResult],
    *,
    threshold: float = 0.15,
) -> HeatmapOverlay:
    """Render a heatmap with labelled suspicious-region boxes."""
    original = _rgb(image)
    results = tuple(results)
    heatmap = merge_heatmaps(original, results)
    colour = cv2.applyColorMap(np.uint8(heatmap * 255), cv2.COLORMAP_TURBO)
    overlay = cv2.addWeighted(original, 0.65, cv2.cvtColor(colour, cv2.COLOR_BGR2RGB), 0.35, 0)
    regions = tuple(
        region
        for result in results
        if result.name in {"forensics", "layout", "face", "ocr"} and result.available
        for region in result.regions
        if region.score >= threshold
    )
    for region in regions:
        x, y, w, h = (int(round(value)) for value in (region.x, region.y, region.w, region.h))
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 0, 0), 2)
        label = f"{region.label} {region.score:.2f}"
        cv2.putText(
            overlay,
            label,
            (x, max(14, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            overlay,
            label,
            (x, max(14, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return HeatmapOverlay(heatmap, overlay, regions)


def _rgb(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError("image must have shape (height, width, 3)")
    return np.clip(array[:, :, :3], 0, 255).astype(np.uint8)
