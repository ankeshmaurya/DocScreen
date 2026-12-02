"""Procedural synthetic identity documents with ground-truth fields and layout boxes.

These are NOT real identity documents and contain no personal data. They give the
research pipeline diverse, labelled material for training and evaluating forensic
detectors, OCR rules, and layout templates.
"""

from __future__ import annotations

import string
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from docscreen.ocr.validators import verhoeff_check

DOC_TYPES = ("aadhaar", "pan", "passport", "driving_licence")
WIDTH, HEIGHT = 800, 500
_FIRST = ("ARJUN", "MEERA", "RAHUL", "ANANYA", "VIKRAM", "SNEHA", "ROHAN", "PRIYA", "KABIR", "ISHA")
_LAST = ("SHARMA", "VERMA", "GUPTA", "NAIR", "REDDY", "SINGH", "IYER", "MEHTA", "KHAN", "DAS")


@dataclass
class SyntheticDocument:
    """A generated document image with its ground truth."""

    image: np.ndarray
    doc_type: str
    fields: dict[str, str]
    photo_box: tuple[int, int, int, int]
    text_boxes: list[tuple[int, int, int, int]]
    text: str
    extras: dict[str, object] = field(default_factory=dict)


def _font(size: int, mono: bool = False) -> ImageFont.ImageFont:
    try:
        import matplotlib

        name = "DejaVuSansMono.ttf" if mono else "DejaVuSans.ttf"
        path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name
        return ImageFont.truetype(str(path), size)
    except (ImportError, OSError):
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()


def _aadhaar_number(rng: np.random.Generator) -> str:
    body = str(int(rng.integers(2, 10))) + "".join(str(int(d)) for d in rng.integers(0, 10, 10))
    for digit in range(10):
        if verhoeff_check(body + str(digit)):
            return body + str(digit)
    raise RuntimeError("no Verhoeff digit found")


def _pan_number(rng: np.random.Generator, surname_initial: str) -> str:
    letters = string.ascii_uppercase
    head = "".join(letters[int(i)] for i in rng.integers(0, 26, 3))
    holder = "P"
    digits = "".join(str(int(d)) for d in rng.integers(0, 10, 4))
    return f"{head}{holder}{surname_initial}{digits}{letters[int(rng.integers(0, 26))]}"


def _mrz_check(value: str) -> str:
    weights = (7, 3, 1)
    total = 0
    for index, char in enumerate(value):
        if char.isdigit():
            number = int(char)
        elif char.isalpha():
            number = ord(char) - 55
        else:
            number = 0
        total += number * weights[index % 3]
    return str(total % 10)


def _mrz(surname: str, given: str, number: str, dob: str, expiry: str, sex: str) -> list[str]:
    """Build a valid TD3 machine readable zone."""
    line1 = f"P<IND{surname}<<{given}".ljust(44, "<")[:44]
    dob6 = dob[8:10] + dob[3:5] + dob[0:2]
    exp6 = expiry[8:10] + expiry[3:5] + expiry[0:2]
    doc9 = number.ljust(9, "<")
    personal = "<" * 14
    line2 = (
        f"{doc9}{_mrz_check(doc9)}IND{dob6}{_mrz_check(dob6)}{sex}{exp6}{_mrz_check(exp6)}"
        f"{personal}{_mrz_check(personal)}"
    )
    composite = line2[0:10] + line2[13:20] + line2[21:43]
    return [line1, line2 + _mrz_check(composite)]


def _portrait(rng: np.random.Generator, size: tuple[int, int]) -> np.ndarray:
    """Draw a textured procedural portrait (not a real face)."""
    width, height = size
    base = rng.integers(150, 235, 3)
    image = np.zeros((height, width, 3), np.float32) + base
    gradient = np.linspace(0.9, 1.1, height)[:, None, None]
    image *= gradient
    skin = np.array([rng.integers(150, 225), rng.integers(105, 175), rng.integers(80, 140)])
    hair = np.array([rng.integers(10, 70)] * 3)
    shirt = rng.integers(30, 200, 3)
    canvas = np.clip(image, 0, 255).astype(np.uint8)
    cx = width // 2
    cv2.ellipse(canvas, (cx, int(height * 1.02)), (int(width * 0.46), int(height * 0.32)), 0, 0, 360, tuple(int(v) for v in shirt), -1)
    cv2.ellipse(canvas, (cx, int(height * 0.42)), (int(width * 0.27), int(height * 0.3)), 0, 0, 360, tuple(int(v) for v in skin), -1)
    cv2.ellipse(canvas, (cx, int(height * 0.28)), (int(width * 0.29), int(height * 0.2)), 0, 180, 360, tuple(int(v) for v in hair), -1)
    for dx in (-0.11, 0.11):
        cv2.circle(canvas, (int(cx + dx * width), int(height * 0.4)), max(2, width // 28), (30, 30, 30), -1)
    cv2.ellipse(canvas, (cx, int(height * 0.56)), (int(width * 0.1), int(height * 0.04)), 0, 0, 180, (90, 40, 40), 2)
    canvas = cv2.GaussianBlur(canvas, (0, 0), 0.8)
    grain = rng.normal(0, 3.0, canvas.shape)
    return np.clip(canvas.astype(np.float32) + grain, 0, 255).astype(np.uint8)


def _background(rng: np.random.Generator, tint: tuple[int, int, int]) -> np.ndarray:
    base = np.zeros((HEIGHT, WIDTH, 3), np.float32) + np.array(tint, np.float32)
    x = np.linspace(-1, 1, WIDTH)[None, :, None]
    y = np.linspace(-1, 1, HEIGHT)[:, None, None]
    base *= 1.0 + 0.04 * (x * float(rng.uniform(-1, 1)) + y * float(rng.uniform(-1, 1)))
    texture = cv2.GaussianBlur(rng.normal(0, 6, (HEIGHT, WIDTH)).astype(np.float32), (0, 0), 6)
    base += texture[..., None]
    return np.clip(base, 0, 255).astype(np.uint8)


def _qr(rng: np.random.Generator, payload: str, size: int) -> np.ndarray:
    """Return a QR code image, using OpenCV's encoder when available."""
    try:
        encoder = cv2.QRCodeEncoder.create()
        code = encoder.encode(payload)
        code = cv2.resize(code, (size, size), interpolation=cv2.INTER_NEAREST)
        return np.repeat(code[..., None], 3, axis=2) if code.ndim == 2 else code
    except (AttributeError, cv2.error):
        modules = (rng.random((29, 29)) > 0.5).astype(np.uint8) * 255
        code = cv2.resize(modules, (size, size), interpolation=cv2.INTER_NEAREST)
        return np.repeat(code[..., None], 3, axis=2)


def make_document(seed: int, doc_type: str | None = None) -> SyntheticDocument:
    """Generate one synthetic document deterministically from a seed."""
    rng = np.random.default_rng(seed)
    kind = doc_type or DOC_TYPES[int(rng.integers(len(DOC_TYPES)))]
    given, surname = _FIRST[int(rng.integers(10))], _LAST[int(rng.integers(10))]
    name = f"{given} {surname}"
    dob = f"{int(rng.integers(1, 29)):02d}/{int(rng.integers(1, 13)):02d}/{int(rng.integers(1965, 2005))}"
    expiry = f"{int(rng.integers(1, 29)):02d}/{int(rng.integers(1, 13)):02d}/{int(rng.integers(2030, 2038))}"
    sex = "M" if rng.random() < 0.5 else "F"
    tints = {
        "aadhaar": (244, 242, 236),
        "pan": (226, 236, 246),
        "passport": (238, 232, 218),
        "driving_licence": (232, 244, 238),
    }
    canvas = _background(rng, tints[kind])
    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    ink = (28, 30, 38)
    accent = tuple(int(v) for v in rng.integers(30, 120, 3))
    draw.rectangle((0, 0, WIDTH, 78), fill=accent)
    draw.ellipse((22, 12, 76, 66), outline=(255, 255, 255), width=3)
    titles = {
        "aadhaar": ("GOVERNMENT OF INDIA", "AADHAAR"),
        "pan": ("INCOME TAX DEPARTMENT", "PERMANENT ACCOUNT NUMBER"),
        "passport": ("REPUBLIC OF INDIA", "PASSPORT"),
        "driving_licence": ("UNION OF INDIA", "DRIVING LICENCE"),
    }
    draw.text((96, 12), titles[kind][0], fill="white", font=_font(24))
    draw.text((96, 44), titles[kind][1], fill="white", font=_font(17))
    photo_w, photo_h = 170, 215
    photo_x = 560 if kind in {"pan", "driving_licence"} else 40
    photo_y = 112
    portrait = _portrait(rng, (photo_w, photo_h))
    arr = np.asarray(image).copy()
    arr[photo_y : photo_y + photo_h, photo_x : photo_x + photo_w] = portrait
    image = Image.fromarray(arr)
    draw = ImageDraw.Draw(image)
    draw.rectangle((photo_x - 2, photo_y - 2, photo_x + photo_w + 2, photo_y + photo_h + 2), outline=ink, width=2)
    text_x = 250 if photo_x < 400 else 40
    fields: dict[str, str] = {"name": name, "dob": dob}
    lines: list[str] = [f"NAME: {name}", f"DOB: {dob}"]
    if kind == "aadhaar":
        number = _aadhaar_number(rng)
        spaced = f"{number[:4]} {number[4:8]} {number[8:]}"
        fields.update(document_number=spaced, gender="MALE" if sex == "M" else "FEMALE")
        lines.append(f"GENDER: {fields['gender']}")
        lines.append(f"AADHAAR {spaced}")
    elif kind == "pan":
        number = _pan_number(rng, surname[0])
        fields.update(document_number=number)
        lines.append(f"FATHER NAME: {_FIRST[int(rng.integers(10))]} {surname}")
        lines.append(f"PAN {number}")
    elif kind == "passport":
        number = string.ascii_uppercase[int(rng.integers(0, 26))] + "".join(
            str(int(d)) for d in rng.integers(0, 10, 7)
        )
        fields.update(document_number=number, expiry=expiry)
        lines.append(f"PASSPORT NO: {number}")
        lines.append(f"EXPIRY: {expiry}")
    else:
        number = f"KA{int(rng.integers(1, 99)):02d}{int(rng.integers(2005, 2022))}{int(rng.integers(1000000, 9999999))}"
        fields.update(document_number=number, expiry=expiry)
        lines.append(f"DL NO: {number}")
        lines.append(f"VALID UNTIL: {expiry}")
    text_boxes: list[tuple[int, int, int, int]] = []
    y = 112
    for line in lines:
        font = _font(26 if line.startswith(("PAN", "AADHAAR")) else 22)
        draw.text((text_x, y), line, fill=ink, font=font)
        left, top, right, bottom = draw.textbbox((text_x, y), line, font=font)
        text_boxes.append((int(left), int(top), int(right - left), int(bottom - top)))
        y += 48
    extras: dict[str, object] = {}
    arr = np.asarray(image).copy()
    if kind == "aadhaar":
        qr = _qr(rng, f"{name}|{dob}|{fields['document_number']}", 130)
        arr[330:460, 620:750] = qr
        extras["qr_box"] = (620, 330, 130, 130)
    image = Image.fromarray(arr)
    draw = ImageDraw.Draw(image)
    if kind == "passport":
        mrz = _mrz(surname, given, number, dob, expiry, sex)
        for index, line in enumerate(mrz):
            draw.text((24, 412 + index * 34), line, fill=ink, font=_font(21, mono=True))
        extras["mrz"] = mrz
        text_boxes.append((24, 412, 752, 68))
    draw.line((text_x, 400, text_x + 180, 405), fill=ink, width=2)
    final = np.asarray(image)
    text = " ".join([titles[kind][0], titles[kind][1], *lines])
    return SyntheticDocument(
        image=final,
        doc_type=kind,
        fields=fields,
        photo_box=(photo_x, photo_y, photo_w, photo_h),
        text_boxes=text_boxes,
        text=text,
        extras=extras,
    )


def portrait_for_attack(seed: int) -> np.ndarray:
    """Return a different procedural portrait used by photo-replacement attacks."""
    return _portrait(np.random.default_rng(seed), (170, 215))
