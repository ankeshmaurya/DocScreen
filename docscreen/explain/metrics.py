"""Pixel-level localization metrics for suspicious-region heatmaps."""

from __future__ import annotations

import numpy as np


def pointing_game(heatmap: np.ndarray, mask: np.ndarray) -> bool:
    """Return whether the heatmap maximum falls inside the ground-truth mask."""
    values = np.asarray(heatmap)
    truth = np.asarray(mask).astype(bool)
    if values.shape != truth.shape:
        raise ValueError("heatmap and mask must have the same shape")
    return bool(truth[np.unravel_index(int(np.argmax(values)), values.shape)])


def intersection_over_union(
    heatmap: np.ndarray,
    mask: np.ndarray,
    *,
    threshold: float | None = None,
) -> float:
    """Compute binary IoU after thresholding a continuous heatmap."""
    values = np.asarray(heatmap, dtype=float)
    truth = np.asarray(mask).astype(bool)
    if values.shape != truth.shape:
        raise ValueError("heatmap and mask must have the same shape")
    cutoff = float(np.quantile(values, 0.99)) if threshold is None else float(threshold)
    predicted = values >= cutoff
    union = np.logical_or(predicted, truth).sum()
    return float(np.logical_and(predicted, truth).sum() / union) if union else 1.0


def pixel_auroc(heatmap: np.ndarray, mask: np.ndarray) -> float:
    """Compute pixel AUROC without requiring scikit-learn."""
    scores = np.asarray(heatmap, dtype=float).ravel()
    labels = np.asarray(mask).astype(bool).ravel()
    positives = scores[labels]
    negatives = scores[~labels]
    if not len(positives) or not len(negatives):
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1]
    ends = np.r_[starts[1:], len(sorted_scores)]
    ranks = np.empty(len(scores), dtype=np.float64)
    for start, end in zip(starts, ends, strict=True):
        ranks[order[start:end]] = (start + 1 + end) / 2
    positive_rank_sum = ranks[labels].sum()
    return float(
        (positive_rank_sum - len(positives) * (len(positives) + 1) / 2)
        / (len(positives) * len(negatives))
    )


# Explicit aliases for experiment code and notebooks.
iou = intersection_over_union
auroc = pixel_auroc
