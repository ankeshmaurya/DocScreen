"""Load IDNet location folders from local metadata without downloading data."""

from __future__ import annotations

import csv
import json
import random
import re
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

from docscreen.data.manifest import ATTACK_TYPES, ManifestRecord

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".npy", ".png", ".tif", ".tiff"}
_FIELD_NAMES = {
    "filename": ("filename", "image", "image_path", "path", "file"),
    "label": ("label", "class", "authenticity"),
    "document_id": ("source_document", "document_id", "doc_id", "template_id", "group_id"),
    "doc_type": ("doc_type", "document_type", "type"),
    "pattern": ("fraud_pattern", "attack_type", "manipulation", "fraud_type", "pattern"),
    "mask": ("mask_path", "mask"),
}
_PATTERN_MAP = {
    "text": "text_replace",
    "text alteration": "text_replace",
    "text replace": "text_replace",
    "text altered": "text_replace",
    "text replacement": "text_replace",
    "text tampering": "text_replace",
    "photo": "photo_replace",
    "face": "photo_replace",
    "photo replacement": "photo_replace",
    "face replacement": "photo_replace",
    "copy move": "copy_move",
    "copy move forgery": "copy_move",
    "copy move attack": "copy_move",
    "clone": "copy_move",
    "cloning": "copy_move",
    "splice": "splice",
    "splicing": "splice",
    "image splicing": "splice",
    "compositing": "splice",
    "inpaint": "inpaint_classical",
    "inpainting": "inpaint_classical",
    "classical inpainting": "inpaint_classical",
    "generative inpainting": "ai_edit",
    "ai inpainting": "ai_edit",
    "diffusion inpainting": "ai_edit",
    "generative ai edit": "ai_edit",
    "ai edit": "ai_edit",
    "ai generated": "ai_edit",
    "generative edit": "ai_edit",
    "deepfake": "ai_edit",
    "presentation": "presentation",
    "screen recapture": "presentation",
    "photocopy": "quality",
    "quality": "quality",
    "other": "other",
}
_GENUINE_LABELS = {"authentic", "genuine", "original", "real"}
_FORGED_LABELS = {"fake", "forged", "fraud", "fraudulent", "tampered"}


def _column(row: dict[str, Any], logical_name: str, *, required: bool = True) -> str:
    lowered = {str(key).strip().lower(): value for key, value in row.items()}
    for candidate in _FIELD_NAMES[logical_name]:
        value = lowered.get(candidate)
        if value is not None and str(value).strip():
            return str(value).strip()
    if required:
        raise ValueError(f"IDNet metadata row is missing {logical_name}")
    return ""


def _metadata_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            rows = payload
        elif isinstance(payload, dict):
            rows = payload.get("records", payload.get("images", payload))
            if isinstance(rows, dict):
                if not all(isinstance(value, dict) for value in rows.values()):
                    raise ValueError(f"{path}: filename mapping values must be objects")
                rows = [dict(value, filename=key) for key, value in rows.items()]
        else:
            rows = []
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: expected a non-empty CSV or JSON record list")
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"{path}: each metadata entry must be an object")
    return rows


def _label(value: str) -> str:
    normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
    if normalized in _GENUINE_LABELS:
        return "genuine"
    if normalized in _FORGED_LABELS:
        return "forged"
    raise ValueError(f"unsupported IDNet label {value!r}; use genuine or forged")


def _attack(value: str) -> str:
    normalized = re.sub(r"[_-]+", " ", value.strip().lower())
    normalized = re.sub(r"\s+", " ", normalized)
    if normalized in _PATTERN_MAP:
        result = _PATTERN_MAP[normalized]
    else:
        result = next(
            (
                mapped
                for phrase, mapped in sorted(
                    _PATTERN_MAP.items(), key=lambda item: len(item[0]), reverse=True
                )
                if len(phrase) > 4 and phrase in normalized
            ),
            "",
        )
    if not result or result not in ATTACK_TYPES:
        raise ValueError(f"unmapped IDNet fraud pattern {value!r}")
    return result


def _doc_type(row: dict[str, Any], image_path: Path, root: Path) -> str:
    value = _column(row, "doc_type", required=False).lower().replace(" ", "_")
    candidates = ("aadhaar", "pan", "passport", "driving_licence", "other")
    if value:
        if value in candidates:
            return value
        raise ValueError(f"unsupported IDNet document type {value!r}")
    searchable = " ".join(
        (image_path.relative_to(root).as_posix().lower(), image_path.stem.lower())
    )
    return next((kind for kind in candidates if kind in searchable), "other")


def _metadata_files(location: Path) -> list[Path]:
    if location.is_file() and location.name.lower() in {"metadata.csv", "metadata.json"}:
        return [location]
    if not location.is_dir():
        raise FileNotFoundError(f"IDNet location does not exist: {location}")
    direct = [
        location / name for name in ("metadata.csv", "metadata.json") if (location / name).is_file()
    ]
    return direct or sorted(
        path
        for path in location.rglob("*")
        if path.is_file() and path.name.lower() in {"metadata.csv", "metadata.json"}
    )


class IDNetAdapter:
    """Convert IDNet location metadata into leakage-grouped manifest rows.

    Location metadata uses one row per image with filename, label,
    source_document and fraud_pattern columns. JSON metadata may use equivalent
    fields or a ``records``/``images`` list.
    """

    def __init__(
        self,
        layout: dict[str, str] | None = None,
        *,
        max_images_per_class: int | None = None,
        seed: int = 42,
    ) -> None:
        if max_images_per_class is not None and max_images_per_class < 1:
            raise ValueError("max_images_per_class must be positive")
        self.layout = layout
        self.max_images_per_class = max_images_per_class
        self.seed = seed

    def build(
        self,
        locations: str | Path | list[str | Path] | tuple[str | Path, ...],
        source: str = "real",
        *,
        max_images_per_class: int | None = None,
        seed: int | None = None,
    ) -> list[ManifestRecord]:
        """Read one or more local locations and optionally cap each label/attack class."""
        if isinstance(locations, (str, Path)):
            roots = [Path(locations)]
        else:
            roots = [Path(location) for location in locations]
        metadata_paths = [path for root in roots for path in _metadata_files(root)]
        if not metadata_paths and self.layout is not None and len(roots) == 1:
            records = self._build_legacy_layout(roots[0], source)
        elif not metadata_paths:
            raise FileNotFoundError(
                "No IDNet metadata.csv or metadata.json found; see docs/DATA_AND_MODEL_CARD.md"
            )
        else:
            records = []
            seen_paths: set[str] = set()
            for metadata_path in metadata_paths:
                location = metadata_path.parent
                for row in _metadata_rows(metadata_path):
                    record = self._record(row, location, source)
                    if record.path in seen_paths:
                        raise ValueError(f"duplicate IDNet image path in metadata: {record.path}")
                    seen_paths.add(record.path)
                    records.append(record)

        limit = (
            max_images_per_class if max_images_per_class is not None else self.max_images_per_class
        )
        if limit is not None:
            sample_seed = self.seed if seed is None else seed
            records = [
                replace(record, seed=str(sample_seed))
                for record in self._subsample(records, limit, sample_seed)
            ]
        return records

    def _record(self, row: dict[str, Any], location: Path, source: str) -> ManifestRecord:
        filename = _column(row, "filename")
        image_path = (location / filename).resolve()
        try:
            image_path.relative_to(location.resolve())
        except ValueError as error:
            raise ValueError(f"IDNet image path escapes its location: {filename}") from error
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
            raise FileNotFoundError(f"IDNet image is missing or unsupported: {image_path}")
        label = _label(_column(row, "label"))
        pattern = _column(row, "pattern", required=label == "forged")
        attack_type = "none" if label == "genuine" else _attack(pattern)
        document_id = _column(row, "document_id")
        doc_type = _doc_type(row, image_path, location.resolve())
        mask_value = _column(row, "mask", required=False)
        mask_path = (location / mask_value).resolve() if mask_value else Path()
        if mask_value:
            try:
                mask_path.relative_to(location.resolve())
            except ValueError as error:
                raise ValueError(f"IDNet mask path escapes its location: {mask_value}") from error
            if not mask_path.is_file():
                raise FileNotFoundError(f"IDNet mask is missing: {mask_path}")
        return ManifestRecord(
            path=str(image_path),
            doc_type=doc_type,
            label=label,
            attack_type=attack_type,
            source=source,
            mask_path=str(mask_path) if mask_value else "",
            group_id=f"idnet-{document_id}",
            location=location.name,
            fraud_pattern=pattern,
        )

    def _build_legacy_layout(self, root: Path, source: str) -> list[ManifestRecord]:
        records: list[ManifestRecord] = []
        assert self.layout is not None
        for label in ("genuine", "forged"):
            folder = root / self.layout.get(label, label)
            for path in sorted(item for item in folder.rglob("*") if item.is_file()):
                if path.suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                attack_type = "none" if label == "genuine" else self._legacy_attack(path)
                mask_root = root / self.layout.get("masks", "masks")
                mask = mask_root / path.relative_to(folder)
                records.append(
                    ManifestRecord(
                        path=str(path),
                        doc_type=_doc_type({}, path, root.resolve()),
                        label=label,
                        attack_type=attack_type,
                        source=source,
                        mask_path=str(mask) if mask.is_file() else "",
                        group_id=f"idnet-{path.stem.split('__', 1)[0].split('_', 1)[0]}",
                        location=root.name,
                    )
                )
        return records

    @staticmethod
    def _legacy_attack(path: Path) -> str:
        try:
            return _attack(path.stem.split("__", 1)[-1])
        except ValueError as error:
            raise ValueError(
                f"{path}: legacy forged image name does not identify a fraud pattern"
            ) from error

    @staticmethod
    def _subsample(records: list[ManifestRecord], limit: int, seed: int) -> list[ManifestRecord]:
        groups: dict[tuple[str, str], list[int]] = defaultdict(list)
        for index, record in enumerate(records):
            groups[(record.label, record.attack_type)].append(index)
        rng = random.Random(seed)
        selected: set[int] = set()
        for indexes in groups.values():
            if len(indexes) > limit:
                selected.update(rng.sample(indexes, limit))
            else:
                selected.update(indexes)
        return [record for index, record in enumerate(records) if index in selected]
