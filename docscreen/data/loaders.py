"""Manifest-backed dataset loading with optional augmentation."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from docscreen.data.adapters.idnet import IDNetAdapter as IDNetAdapter
from docscreen.data.manifest import ManifestRecord, read_manifest

try:
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover - used when the optional ML extra is absent

    class Dataset:  # type: ignore[no-redef]
        """Minimal fallback matching the Dataset protocol."""

        pass


class ManifestDataset(Dataset):
    """Read image samples and metadata from a manifest."""

    def __init__(
        self,
        manifest: str | Path | list[ManifestRecord],
        transform: Callable[[Any], Any] | None = None,
        target_transform: Callable[[Any], Any] | None = None,
    ) -> None:
        self.records = read_manifest(manifest) if not isinstance(manifest, list) else manifest
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        image = _read_image(Path(record.path))
        if self.transform:
            image = self.transform(image)
        target: Any = int(record.label == "forged")
        if self.target_transform:
            target = self.target_transform(target)
        return {"image": image, "target": target, "record": record}


def _read_image(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.load(path)
    try:
        from PIL import Image
    except ImportError as error:
        raise RuntimeError("Pillow is required for non-NPY image manifests") from error
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))
