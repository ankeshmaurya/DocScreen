"""QR decoding and structured identity payload extraction.

The Aadhaar secure QR payload is decoded structurally only. This module does
not verify UIDAI signatures because real UIDAI public keys and signature
validation are intentionally outside this project.
"""

from __future__ import annotations

import base64
import bz2
import gzip
import re
import zlib
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class QRData:
    """Structured data decoded from one QR payload."""

    raw: str
    format: str = "unknown"
    name: str | None = None
    dob: str | None = None
    gender: str | None = None
    document_number: str | None = None
    photo: np.ndarray | None = None
    fields: dict[str, str] = field(default_factory=dict)
    box: tuple[float, float, float, float] | None = None
    valid: bool = True
    reason: str | None = None


def decode_qr(image: np.ndarray) -> QRData | None:
    """Decode a QR image with OpenCV, then optional pyzbar fallback."""
    array = np.asarray(image)
    detector = cv2.QRCodeDetector()
    try:
        value, points, _ = detector.detectAndDecode(array)
    except cv2.error:
        value, points = "", None
    if value:
        return parse_qr_payload(value, _points_box(points))
    try:
        from pyzbar.pyzbar import decode

        decoded = decode(array)
    except (ImportError, OSError):
        return None
    for item in decoded:
        payload = item.data.decode("utf-8", errors="replace")
        return parse_qr_payload(payload, _rect_box(item.rect))
    return None


def parse_qr_payload(
    payload: str | bytes, box: tuple[float, float, float, float] | None = None
) -> QRData:
    """Parse readable, compressed, or big-integer Aadhaar-style payloads."""
    raw_bytes = payload.encode() if isinstance(payload, str) else bytes(payload)
    candidates = [raw_bytes]
    candidates.extend(_decompressed(raw_bytes))
    if raw_bytes.isdigit():
        try:
            integer = int(raw_bytes)
            size = max(1, (integer.bit_length() + 7) // 8)
            candidates.extend(_decompressed(integer.to_bytes(size, "big")))
        except (OverflowError, ValueError):
            pass
    for candidate in candidates:
        text = candidate.decode("utf-8", errors="replace").strip("\x00\r\n ")
        fields = _parse_fields(text)
        if fields:
            format_name = "aadhaar_secure" if _looks_aadhaar(fields, text) else "structured"
            photo = _photo(fields)
            return QRData(
                raw=text,
                format=format_name,
                name=_first(fields, "name", "resident", "full_name"),
                dob=_first(fields, "dob", "date_of_birth", "birthdate"),
                gender=_first(fields, "gender", "sex"),
                document_number=_first(fields, "uid", "aadhaar", "id", "document_number"),
                photo=photo,
                fields=fields,
                box=box,
                reason="UIDAI signature is not verified"
                if format_name == "aadhaar_secure"
                else None,
            )
    return QRData(raw=raw_bytes.decode("utf-8", errors="replace"), box=box)


def _decompressed(value: bytes) -> list[bytes]:
    candidates = []
    for function in (zlib.decompress, gzip.decompress, bz2.decompress):
        try:
            decoded = function(value)
        except (OSError, EOFError, ValueError, zlib.error):
            continue
        if decoded not in candidates:
            candidates.append(decoded)
    return candidates


def _parse_fields(text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for match in re.finditer(r"([A-Za-z][A-Za-z _-]{1,30})\s*[:=]\s*([^|;\n,]+)", text):
        result[match.group(1).strip().lower().replace(" ", "_")] = match.group(2).strip()
    for key, pattern in {
        "name": r"<(?:name|residentName)>([^<]+)",
        "dob": r"<(?:dob|dateOfBirth)>([^<]+)",
        "gender": r"<(?:gender|sex)>([^<]+)",
        "uid": r"<(?:uid|aadhaar)>([^<]+)",
    }.items():
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            result[key] = match.group(1).strip()
    return result


def _looks_aadhaar(fields: dict[str, str], text: str) -> bool:
    number = _first(fields, "uid", "aadhaar")
    return (
        bool(number and re.fullmatch(r"\d{4}\s?\d{4}\s?\d{4}", number)) or "aadhaar" in text.lower()
    )


def _first(fields: dict[str, str], *names: str) -> str | None:
    return next((fields[name] for name in names if fields.get(name)), None)


def _photo(fields: dict[str, str]) -> np.ndarray | None:
    """Decode an optional base64 image field from a structured payload."""
    encoded = _first(fields, "photo", "photo_base64", "portrait")
    if not encoded:
        return None
    try:
        decoded = base64.b64decode(encoded, validate=True)
        image = cv2.imdecode(np.frombuffer(decoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    except (ValueError, cv2.error):
        return None
    return image


def _points_box(points: np.ndarray | None) -> tuple[float, float, float, float] | None:
    if points is None:
        return None
    values = np.asarray(points).reshape(-1, 2)
    return _rect_box(
        (
            float(values[:, 0].min()),
            float(values[:, 1].min()),
            float(values[:, 0].max() - values[:, 0].min()),
            float(values[:, 1].max() - values[:, 1].min()),
        )
    )


def _rect_box(rect: Any) -> tuple[float, float, float, float] | None:
    if rect is None:
        return None
    if isinstance(rect, (tuple, list)):
        return tuple(float(value) for value in rect[:4])
    return tuple(float(getattr(rect, name)) for name in ("left", "top", "width", "height"))
