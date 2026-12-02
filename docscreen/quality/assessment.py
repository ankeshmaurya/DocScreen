"""Deterministic document-image quality assessment."""

import numpy as np

from docscreen.core.schemas import ModuleResult


def assess_quality(image: np.ndarray) -> ModuleResult:
    """Estimate blur and exposure risk from a normalized or uint8 image."""
    array = np.asarray(image, dtype=np.float32)
    if array.ndim == 3:
        gray = array.mean(axis=2)
    elif array.ndim == 2:
        gray = array
    else:
        raise ValueError("image must be two- or three-dimensional")
    scale = 255.0 if gray.max(initial=0) > 1.0 else 1.0
    normalized = gray / scale
    variance = float(np.var(normalized))
    blur_risk = max(0.0, min(1.0, 1.0 - variance / 0.08))
    exposure = float(np.mean((normalized < 0.04) | (normalized > 0.96)))
    risk = min(1.0, 0.65 * blur_risk + 0.35 * exposure)
    reasons = []
    if blur_risk > 0.5:
        reasons.append("low image contrast may obscure document details")
    if exposure > 0.15:
        reasons.append("overexposed or underexposed regions detected")
    return ModuleResult(
        "quality",
        risk,
        min(1.0, 0.5 + variance * 4),
        heatmap=[[risk]],
        reasons=tuple(reasons),
    )
