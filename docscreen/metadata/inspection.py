"""File metadata inspection with deliberately low-confidence evidence."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import ExifTags, Image

from docscreen.core.schemas import ModuleResult

EDITORS = ("photoshop", "gimp", "canva", "adobe", "paint.net", "editor")


def read_metadata(source: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    """Read EXIF, file properties, ICC clues, and PDF producer metadata."""
    if isinstance(source, Mapping):
        return dict(source)
    path = Path(source)
    result: dict[str, Any] = {"path": str(path), "suffix": path.suffix.lower()}
    try:
        stat = path.stat()
        result.update(
            file_size=stat.st_size,
            created_at=datetime.fromtimestamp(stat.st_ctime).isoformat(),
            modified_at=datetime.fromtimestamp(stat.st_mtime).isoformat(),
        )
    except OSError:
        return result
    if path.suffix.lower() == ".pdf":
        _read_pdf_metadata(path, result)
        return result
    try:
        with Image.open(path) as image:
            result["format"] = image.format
            result["mode"] = image.mode
            result["icc_profile_present"] = image.info.get("icc_profile") is not None
            result["thumbnail_present"] = "thumbnail" in image.info or "exif" in image.info
            for key, value in image.info.items():
                if isinstance(value, (str, int, float)):
                    result[key.lower().replace(" ", "_")] = str(value)
            exif = image.getexif()
            for key, value in exif.items():
                name = ExifTags.TAGS.get(key, str(key)).lower().replace(" ", "_")
                result[name] = str(value)
    except (OSError, ValueError):
        result["read_error"] = True
    return result


def inspect_metadata(metadata: str | Path | Mapping[str, Any]) -> ModuleResult:
    """Return weak metadata anomalies; missing metadata is not treated as fraud."""
    values = read_metadata(metadata)
    if not values:
        return ModuleResult(
            "metadata",
            None,
            0.0,
            available=False,
            reasons=("metadata was not available for inspection",),
        )
    software = str(values.get("software", "")).lower()
    reasons: list[str] = []
    score = 0.05
    if any(marker in software for marker in EDITORS):
        score = 0.8
        reasons.append("editing software marker found in metadata")
    created = _date(values.get("created_at") or values.get("date_time_original"))
    modified = _date(values.get("modified_at") or values.get("date_time"))
    if created and modified and modified > created:
        score = max(score, 0.35)
        reasons.append("modification time is later than the creation/original-capture time")
    claims_photo = bool(values.get("claims_camera_photo", False))
    if claims_photo and not any(key in values for key in ("make", "model", "camera_model_name")):
        score = max(score, 0.2)
        reasons.append("camera information is missing from an image claiming to be a photo")
    if values.get("thumbnail_mismatch"):
        score = max(score, 0.45)
        reasons.append("embedded thumbnail differs from the main image")
    if values.get("icc_profile_present") is False:
        score = max(score, 0.12)
        reasons.append("embedded colour profile is missing")
    if values.get("producer"):
        reasons.append(f"PDF producer metadata: {values['producer']}")
        score = max(score, 0.3 if "pdf" in str(values.get("suffix", "")) else score)
    if not reasons:
        reasons.append("no strong metadata anomaly found")
    return ModuleResult(
        "metadata",
        float(np.clip(score, 0, 1)),
        0.45,
        heatmap=[[float(np.clip(score, 0, 1))]],
        reasons=reasons,
        details={"metadata": values, "low_confidence": True},
    )


def _read_pdf_metadata(path: Path, result: dict[str, Any]) -> None:
    try:
        from pypdf import PdfReader

        metadata = PdfReader(str(path)).metadata or {}
        result.update({str(key).strip("/").lower(): str(value) for key, value in metadata.items()})
    except (ImportError, OSError, ValueError):
        result["pdf_metadata_unavailable"] = True


def _date(value: Any) -> datetime | None:
    if not value:
        return None
    text = str(value).replace("Z", "")
    for pattern in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text[:19], pattern)
        except ValueError:
            continue
    return None
