"""Simple image-forensics baseline features."""

import numpy as np

from docscreen.core.schemas import ModuleResult


def analyze_forensics(image: np.ndarray) -> ModuleResult:
    """Flag unusually strong local pixel transitions as possible edits."""
    array = np.asarray(image, dtype=np.float32)
    if array.ndim == 3:
        array = array.mean(axis=2)
    if array.ndim != 2:
        raise ValueError("image must be two- or three-dimensional")
    scale = 255.0 if array.max(initial=0) > 1.0 else 1.0
    image_float = array / scale
    gradient = (
        np.abs(np.diff(image_float, axis=0)).mean() + np.abs(np.diff(image_float, axis=1)).mean()
    )
    risk = max(0.0, min(1.0, (float(gradient) - 0.08) / 0.25))
    reasons = ("unusually strong local pixel transitions detected",) if risk > 0.5 else ()
    return ModuleResult(
        "forensics",
        risk,
        0.65,
        heatmap=[[risk]],
        reasons=reasons,
        metadata={"gradient": float(gradient)},
    )
