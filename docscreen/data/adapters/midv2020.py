"""Read local MIDV-2020 photos and scans as genuine-only examples."""

from __future__ import annotations

import re
from pathlib import Path

from docscreen.data.manifest import ManifestRecord

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
_GENERIC_PARTS = {
    "data",
    "image",
    "images",
    "photo",
    "photos",
    "scan",
    "scans",
    "video",
    "videos",
    "frame",
    "frames",
    "midv-2020",
    "midv2020",
}


def _document_key(path: Path, root: Path) -> str:
    relative = path.relative_to(root)
    for part in relative.parts[:-1]:
        if re.fullmatch(r"(?i)(?:id|doc|document)[_-]?[a-z0-9-]+", part):
            return part.lower()
    stem = path.stem.lower()
    stem = re.sub(
        r"(?i)(?:[_-](?:photo|scan|scanned|frame|image|img|capture|front|back))+(?:[_-]?\d+)*$",
        "",
        stem,
    )
    stem = re.sub(r"(?i)(?:[_-](?:frame|image|img|capture))[_-]?\d+$", "", stem)
    parent_parts = [
        part.lower() for part in relative.parts[:-1] if part.lower() not in _GENERIC_PARTS
    ]
    return "/".join((*parent_parts, stem)) or stem or path.name.lower()


def _doc_type(path: Path, root: Path) -> str:
    searchable = " ".join(part.lower() for part in path.relative_to(root).parts)
    if "driving_licence" in searchable or "driving licence" in searchable:
        return "driving_licence"
    return next(
        (kind for kind in ("aadhaar", "pan", "passport") if kind in searchable),
        "other",
    )


class MIDV2020Adapter:
    """Load image files under a locally obtained MIDV-2020 root.

    All examples are labelled genuine with attack type ``none``. The adapter does
    not download files and does not create forged labels.
    """

    def build(self, root: str | Path) -> list[ManifestRecord]:
        """Create genuine-only records for supported image files below ``root``."""
        base = Path(root)
        if not base.is_dir():
            raise FileNotFoundError(f"MIDV-2020 folder does not exist: {base}")
        paths = sorted(
            path
            for path in base.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not paths:
            raise FileNotFoundError(f"No supported MIDV-2020 images found under {base}")
        return [
            ManifestRecord(
                path=str(path),
                doc_type=_doc_type(path, base),
                label="genuine",
                attack_type="none",
                source="real",
                group_id=f"midv2020-{_document_key(path, base)}",
                location="midv2020",
            )
            for path in paths
        ]
