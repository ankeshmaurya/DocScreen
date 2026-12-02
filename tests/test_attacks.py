"""Tests for tamper generators and capture degradations."""

import numpy as np
import pytest

from docscreen.data.attacks import (
    generate_copy_move,
    generate_photo_replace,
    generate_splice,
    generate_text_replace,
)
from docscreen.explain.metrics import pixel_auroc
from docscreen.data.degrade import (
    defocus_blur,
    glare,
    jpeg_recompression,
    motion_blur,
    perspective_warp,
    photocopy,
    printed_rephotographed,
    screen_capture,
)


@pytest.fixture
def image() -> np.ndarray:
    result = np.zeros((32, 48, 3), dtype=np.uint8)
    result[:, :, 0] = np.arange(48, dtype=np.uint8)
    result[8:16, 8:20] = 220
    return result


def _assert_modified(image: np.ndarray, forged: np.ndarray, mask: np.ndarray) -> None:
    assert mask.dtype == np.uint8
    assert mask.sum() > 0
    assert np.abs(forged.astype(int) - image.astype(int))[mask.astype(bool)].sum() > 0


def test_text_replace_mask_covers_change(image: np.ndarray) -> None:
    forged, mask = generate_text_replace(image, [(8, 8, 16, 8)], new_text="X")
    _assert_modified(image, forged, mask)


def test_photo_replace_mask_covers_change(image: np.ndarray) -> None:
    forged, mask = generate_photo_replace(
        image, (8, 8, 16, 12), np.full((8, 8, 3), 255, dtype=np.uint8)
    )
    _assert_modified(image, forged, mask)


def test_copy_move_mask_covers_destination(image: np.ndarray) -> None:
    forged, mask = generate_copy_move(image, (8, 8, 8, 8), (30, 20))
    _assert_modified(image, forged, mask)


def test_splice_mask_covers_target(image: np.ndarray) -> None:
    forged, mask = generate_splice(image, np.full_like(image, 255), (8, 8, 12, 10))
    _assert_modified(image, forged, mask)


def test_pixel_auroc_handles_ties_without_pairwise_pixel_matrix() -> None:
    heatmap = np.asarray([[0.1, 0.5], [0.5, 0.9]])
    mask = np.asarray([[0, 1], [0, 1]])

    assert pixel_auroc(heatmap, mask) == pytest.approx(0.875)


@pytest.mark.parametrize(
    "transform",
    [
        motion_blur,
        defocus_blur,
        glare,
        perspective_warp,
        jpeg_recompression,
        photocopy,
        screen_capture,
        printed_rephotographed,
    ],
)
def test_capture_simulators_preserve_shape(image: np.ndarray, transform) -> None:
    assert transform(image, 0.5).shape == image.shape
