"""Ephemeral filesystem storage for API images and overlays."""

from __future__ import annotations

import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class StoredScreen:
    """In-memory index entry for one expiring screening."""

    identifier: str
    created_at: float
    expires_at: float
    image_path: Path
    overlay_paths: dict[str, Path]
    response: object
    report: object
    events: list[dict[str, object]]


class EphemeralStorage:
    """Store only sanitized PNGs below a temporary directory with TTL cleanup."""

    def __init__(self, ttl_seconds: int = 1800) -> None:
        self.ttl_seconds = max(1, int(ttl_seconds))
        self.root = Path(tempfile.gettempdir()) / "docscreen-api"
        self.root.mkdir(parents=True, exist_ok=True)
        self.records: dict[str, StoredScreen] = {}

    def cleanup(self) -> None:
        """Remove expired records and their files."""
        now = time.time()
        expired = [key for key, value in self.records.items() if value.expires_at <= now]
        for key in expired:
            record = self.records.pop(key)
            shutil.rmtree(record.image_path.parent, ignore_errors=True)
        for directory in self.root.iterdir():
            if directory.is_dir() and directory.stat().st_mtime + self.ttl_seconds <= now:
                shutil.rmtree(directory, ignore_errors=True)

    def create(self, identifier: str, image: np.ndarray) -> Path:
        """Write an RGB PNG, which strips EXIF and other source metadata."""
        self.cleanup()
        directory = self.root / identifier
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "image.png"
        success, encoded = cv2.imencode(
            ".png", cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        )
        if not success:
            raise ValueError("could not encode sanitized image")
        path.write_bytes(encoded.tobytes())
        return path

    def save_overlay(self, identifier: str, module: str, image: np.ndarray) -> Path:
        """Write a transparent RGBA overlay at the original image resolution."""
        directory = self.root / identifier
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{module}.png"
        success, encoded = cv2.imencode(".png", np.asarray(image))
        if not success:
            raise ValueError(f"could not encode {module} overlay")
        path.write_bytes(encoded.tobytes())
        return path

    def add(self, record: StoredScreen) -> None:
        """Index a newly created record."""
        self.records[record.identifier] = record

    def get(self, identifier: str) -> StoredScreen | None:
        """Return a live record, if one exists."""
        self.cleanup()
        return self.records.get(identifier)
