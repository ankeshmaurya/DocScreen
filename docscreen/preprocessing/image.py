"""Dependency-light image preparation helpers."""

import numpy as np


def normalize_image(image: np.ndarray, size: tuple[int, int] = (256, 256)) -> np.ndarray:
    """Convert an image to float32 RGB and resize with nearest-neighbour sampling."""
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    if array.ndim != 3 or array.shape[2] not in (1, 3, 4):
        raise ValueError("image must have shape (height, width, channels)")
    if array.shape[2] == 1:
        array = np.repeat(array, 3, axis=2)
    if array.shape[2] == 4:
        array = array[:, :, :3]
    height, width = size
    y = np.linspace(0, array.shape[0] - 1, height).astype(int)
    x = np.linspace(0, array.shape[1] - 1, width).astype(int)
    resized = array[np.ix_(y, x)]
    return resized.astype(np.float32) / (255.0 if resized.max(initial=0) > 1.0 else 1.0)
