"""Cross-check QR/MRZ identity fields against OCR fields."""

from __future__ import annotations

import re
from collections.abc import Mapping
from difflib import SequenceMatcher
from typing import Any


def compare_code_fields(code: Any, ocr_fields: Any) -> list[str]:
    """Return human-readable mismatches between machine and OCR fields."""
    source = _fields(code)
    target = _fields(ocr_fields)
    mismatches = []
    for name in (
        "name",
        "gender",
        "dob",
        "date_of_birth",
        "document_number",
        "expiry",
        "expiry_date",
    ):
        expected = _get(source, name)
        observed = _get(target, name)
        if not expected or not observed:
            continue
        if name == "name":
            matches = _similar(_normal_text(expected), _normal_text(observed)) >= 0.82
        else:
            matches = _normal_text(expected) == _normal_text(observed)
        if not matches:
            mismatches.append(f"{name.replace('_', ' ')} differs between code and OCR")
    return mismatches


def _fields(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if hasattr(value, "fields") and isinstance(value.fields, Mapping):
        return value.fields
    return vars(value) if hasattr(value, "__dict__") else {}


def _get(fields: Mapping[str, Any], name: str) -> str | None:
    aliases = {
        "name": ("name", "full_name"),
        "dob": ("dob", "date_of_birth"),
        "date_of_birth": ("date_of_birth", "dob"),
        "document_number": ("document_number", "uid", "aadhaar"),
        "expiry": ("expiry", "expiry_date"),
        "expiry_date": ("expiry_date", "expiry"),
        "gender": ("gender", "sex"),
    }
    value = next((fields.get(key) for key in aliases.get(name, (name,)) if fields.get(key)), None)
    return str(value) if value is not None else None


def _normal_text(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(value).upper())


def _similar(first: str, second: str) -> float:
    return SequenceMatcher(None, first, second).ratio()
