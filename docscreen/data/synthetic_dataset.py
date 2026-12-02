"""Build labelled genuine and tampered synthetic documents with ground-truth masks.

Capture simulation (noise, blur, lighting, JPEG, mild perspective) is applied to the
whole image AFTER tampering, so global statistics do not reveal which images were edited.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw

from docscreen.data.attacks.generators import (
    generate_copy_move,
    generate_photo_replace,
    generate_splice,
)
from docscreen.data.synthetic_docs import (
    DOC_TYPES,
    SyntheticDocument,
    _font,
    make_document,
    portrait_for_attack,
)

ATTACKS = (
    "text_replace",
    "photo_replace",
    "copy_move",
    "splice",
    "inpaint_classical",
)


@dataclass
class Sample:
    """One generated image with its label and ground truth."""

    image: np.ndarray
    mask: np.ndarray
    attack: str
    doc_type: str
    doc_seed: int


def doc_type_for(seed: int) -> str:
    """Deterministically balance document types across seeds."""
    return DOC_TYPES[seed % len(DOC_TYPES)]


def _text_replace(doc: SyntheticDocument, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    candidates = [box for box in doc.text_boxes if box[2] < 600 and 14 <= box[3] <= 48]
    x, y, w, h = candidates[int(rng.integers(len(candidates)))]
    pad = 3
    x0, y0 = max(0, x - pad), max(0, y - pad)
    w, h = min(w + 2 * pad, doc.image.shape[1] - x0), min(h + 2 * pad, doc.image.shape[0] - y0)
    mask = np.zeros(doc.image.shape[:2], np.uint8)
    mask[y0 : y0 + h, x0 : x0 + w] = 1
    clean = cv2.inpaint(doc.image, mask * 255, 3, cv2.INPAINT_TELEA)
    pil = Image.fromarray(clean)
    draw = ImageDraw.Draw(pil)
    digits = "".join(str(int(d)) for d in rng.integers(0, 10, max(5, w // 16)))
    size = 26 if h >= 34 else 22
    draw.text((x0 + pad, y0 + pad - 2), f"{digits}", fill=(28, 30, 38), font=_font(size))
    return np.asarray(pil), mask


def _random_box(
    rng: np.random.Generator, shape: tuple[int, int], size: tuple[int, int]
) -> tuple[int, int, int, int]:
    w, h = size
    x = int(rng.integers(8, shape[1] - w - 8))
    y = int(rng.integers(90, shape[0] - h - 8))
    return x, y, w, h


def apply_attack(
    doc: SyntheticDocument, attack: str, rng: np.random.Generator, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Apply one attack and return (image, mask)."""
    image = doc.image
    shape = image.shape[:2]
    if attack == "text_replace":
        return _text_replace(doc, rng)
    if attack == "photo_replace":
        return generate_photo_replace(image, doc.photo_box, portrait_for_attack(seed + 7919))
    if attack == "copy_move":
        size = (int(rng.integers(110, 200)), int(rng.integers(50, 110)))
        source = _random_box(rng, shape, size)
        for _ in range(20):
            destination = _random_box(rng, shape, size)
            if abs(destination[0] - source[0]) > size[0] or abs(destination[1] - source[1]) > size[1]:
                break
        return generate_copy_move(image, source, (destination[0], destination[1]))
    if attack == "splice":
        other = make_document(seed + 104729, doc_type_for(seed + 1)).image
        size = (int(rng.integers(110, 210)), int(rng.integers(50, 120)))
        crop = _random_box(rng, shape, size)
        patch = other[crop[1] : crop[1] + size[1], crop[0] : crop[0] + size[0]]
        target = _random_box(rng, shape, size)
        return generate_splice(image, patch, target)
    if attack == "inpaint_classical":
        size = (int(rng.integers(80, 170)), int(rng.integers(30, 70)))
        box = _random_box(rng, shape, size)
        mask = np.zeros(shape, np.uint8)
        mask[box[1] : box[1] + size[1], box[0] : box[0] + size[0]] = 1
        edited = cv2.inpaint(image, mask * 255, 3, cv2.INPAINT_TELEA)
        return edited, mask
    raise ValueError(f"unknown attack: {attack}")


def capture(
    image: np.ndarray, mask: np.ndarray, rng: np.random.Generator, strength: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a camera/scanner capture applied to the whole image."""
    height, width = image.shape[:2]
    out = image.astype(np.float32)
    mask_out = mask
    if rng.random() < 0.35 * min(strength, 1.5):
        jitter = (rng.uniform(-1, 1, (4, 2)) * 14 * strength).astype(np.float32)
        src = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
        matrix = cv2.getPerspectiveTransform(src, src + jitter)
        out = cv2.warpPerspective(out, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
        mask_out = cv2.warpPerspective(
            mask.astype(np.uint8), matrix, (width, height), flags=cv2.INTER_NEAREST
        )
    contrast = float(rng.uniform(0.9, 1.1))
    brightness = float(rng.uniform(-12, 12))
    out = out * contrast + brightness
    sigma = float(rng.uniform(0.0, 0.8)) * strength
    if sigma > 0.15:
        out = cv2.GaussianBlur(out, (0, 0), sigma)
    out += rng.normal(0, float(rng.uniform(0.5, 3.0)) * strength, out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    low = int(55 - 15 * (strength - 1)) if strength > 1 else 55
    for _ in range(2 if rng.random() < 0.4 else 1):
        quality = int(rng.integers(max(25, low), 96))
        ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            out = cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return out, mask_out


def build_sample(
    doc_seed: int, attack: str | None, *, capture_strength: float = 1.0, doc_type: str | None = None
) -> Sample:
    """Build one genuine (attack=None) or tampered sample from a document seed."""
    kind = doc_type or doc_type_for(doc_seed)
    doc = make_document(doc_seed, kind)
    attack_name = attack or "none"
    rng = np.random.default_rng(doc_seed * 31 + (ATTACKS.index(attack) + 1 if attack else 0))
    if attack:
        image, mask = apply_attack(doc, attack, rng, doc_seed)
    else:
        image, mask = doc.image, np.zeros(doc.image.shape[:2], np.uint8)
    image, mask = capture(image, mask, rng, capture_strength)
    return Sample(image=image, mask=mask.astype(np.uint8), attack=attack_name, doc_type=kind, doc_seed=doc_seed)
