"""Deterministic document manipulation generators with ground-truth masks."""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def _image(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim not in (2, 3) or array.size == 0:
        raise ValueError("image must be a non-empty 2D or 3D array")
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    if array.shape[2] == 4:
        array = array[:, :, :3]
    return array.astype(np.uint8, copy=True)


def _mask(shape: tuple[int, int], box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = box
    result = np.zeros(shape, dtype=np.uint8)
    result[max(0, y) : min(shape[0], y + h), max(0, x) : min(shape[1], x + w)] = 1
    return result


def _box(box: tuple[int, int, int, int], shape: tuple[int, int]) -> tuple[int, int, int, int]:
    x, y, w, h = box
    if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > shape[1] or y + h > shape[0]:
        raise ValueError("box must be positive and inside the image")
    return box


def generate_text_replace(
    image: np.ndarray,
    field_boxes: list[tuple[int, int, int, int]] | None = None,
    *,
    new_text: str = "REPLACED",
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Inpaint a text field and render replacement text with matched local colour."""
    output = _image(image)
    boxes = field_boxes or [(0, 0, output.shape[1], max(1, output.shape[0] // 4))]
    rng = np.random.default_rng(seed)
    box = _box(boxes[int(rng.integers(len(boxes)))], output.shape[:2])
    x, y, w, h = box
    mask = _mask(output.shape[:2], box)
    inpaint_mask = cv2.dilate(mask * 255, np.ones((3, 3), np.uint8))
    clean = cv2.inpaint(output, inpaint_mask, 3, cv2.INPAINT_TELEA)
    pil = Image.fromarray(clean)
    draw = ImageDraw.Draw(pil)
    local = output[max(0, y - 2) : y + h + 2, x : x + w]
    luminance = local.mean(axis=2)
    ink = local[luminance <= np.quantile(luminance, 0.4)]
    colour = tuple(int(value) for value in np.median(ink if len(ink) else local, axis=0))
    font = ImageFont.load_default()
    draw.text((x + 2, y + max(0, h // 5)), new_text, fill=colour, font=font)
    result = np.asarray(pil)
    noise = rng.normal(0, 1.5, result.shape).astype(np.int16)
    result = np.clip(result.astype(np.int16) + noise * mask[..., None], 0, 255).astype(np.uint8)
    return result, mask


def generate_photo_replace(
    image: np.ndarray,
    photo_box: tuple[int, int, int, int],
    replacement: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Replace a portrait with a resized, colour-matched, feathered crop."""
    output = _image(image)
    x, y, w, h = _box(photo_box, output.shape[:2])
    source = cv2.resize(_image(replacement), (w, h), interpolation=cv2.INTER_AREA).astype(
        np.float32
    )
    target = output[y : y + h, x : x + w].astype(np.float32)
    source += target.mean(axis=(0, 1), keepdims=True) - source.mean(axis=(0, 1), keepdims=True)
    feather = cv2.GaussianBlur(np.ones((h, w), np.float32), (0, 0), max(1.0, min(w, h) / 8))
    feather = feather[..., None]
    output[y : y + h, x : x + w] = np.clip(
        source * feather + target * (1 - feather), 0, 255
    ).astype(np.uint8)
    return output, _mask(output.shape[:2], photo_box)


def generate_copy_move(
    image: np.ndarray,
    source_box: tuple[int, int, int, int],
    destination: tuple[int, int],
    *,
    angle: float = 0.0,
    scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Copy a patch within the image with optional rotation and scale."""
    output = _image(image)
    sx, sy, sw, sh = _box(source_box, output.shape[:2])
    patch = output[sy : sy + sh, sx : sx + sw]
    if scale != 1.0:
        patch = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    if angle:
        matrix = cv2.getRotationMatrix2D((patch.shape[1] / 2, patch.shape[0] / 2), angle, 1)
        patch = cv2.warpAffine(patch, matrix, (patch.shape[1], patch.shape[0]))
    dx, dy = destination
    if (
        dx < 0
        or dy < 0
        or dx + patch.shape[1] > output.shape[1]
        or dy + patch.shape[0] > output.shape[0]
    ):
        raise ValueError("destination patch must be inside the image")
    output[dy : dy + patch.shape[0], dx : dx + patch.shape[1]] = patch
    return output, _mask(output.shape[:2], (dx, dy, patch.shape[1], patch.shape[0]))


def generate_splice(
    image: np.ndarray,
    source: np.ndarray,
    target_box: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Paste an external document region using Gaussian edge blending."""
    output = _image(image)
    x, y, w, h = _box(target_box, output.shape[:2])
    patch = cv2.resize(_image(source), (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    target = output[y : y + h, x : x + w].astype(np.float32)
    alpha = cv2.GaussianBlur(np.ones((h, w), np.float32), (0, 0), max(1.0, min(w, h) / 10))[
        ..., None
    ]
    output[y : y + h, x : x + w] = np.clip(patch * alpha + target * (1 - alpha), 0, 255).astype(
        np.uint8
    )
    return output, _mask(output.shape[:2], target_box)


