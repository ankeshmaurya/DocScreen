"""Download and verify optional pretrained model files."""

from __future__ import annotations

import hashlib
import urllib.error
import urllib.request
from pathlib import Path

from docscreen.models_hub.registry import MODEL_REGISTRY, ModelSpec


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manual_message(name: str, spec: ModelSpec, path: Path) -> str:
    """Build actionable instructions for models without an automatic artifact."""
    extra = (
        " TruFor weights must come from the official GRIP-UNINA repository."
        if name == "trufor"
        else ""
    )
    return (
        f"Manual download required for {name}: obtain version {spec.version} from "
        f"{spec.source}, then place the weights at {path}.{extra}"
    )


def download_model(
    name: str,
    *,
    weights_dir: str | Path = "weights",
    timeout: int = 60,
) -> Path:
    """Download one registered model, skipping verified existing files."""
    if name not in MODEL_REGISTRY:
        raise KeyError(f"unknown model: {name}")
    spec = MODEL_REGISTRY[name]
    path = Path(weights_dir) / spec.local_path
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if spec.sha256 and sha256_file(path) != spec.sha256:
            raise ValueError(f"checksum mismatch for existing {name} weights at {path}")
        print(f"{name}: weights already present at {path}")
        return path
    if name in {"trufor", "ngiml"}:
        print(_manual_message(name, spec, path))
        return path
    try:
        urllib.request.urlretrieve(spec.source, path)
    except (OSError, urllib.error.URLError) as error:
        print(f"{name}: automatic download failed ({error}).")
        print(_manual_message(name, spec, path))
        return path
    if spec.sha256 and sha256_file(path) != spec.sha256:
        path.unlink(missing_ok=True)
        raise ValueError(f"checksum mismatch after downloading {name}")
    print(f"{name}: downloaded weights to {path}")
    return path


def download_all(
    names: list[str] | tuple[str, ...] | None = None,
    *,
    weights_dir: str | Path = "weights",
) -> dict[str, Path]:
    """Download selected registered models and return their target paths."""
    selected = list(names or MODEL_REGISTRY)
    return {name: download_model(name, weights_dir=weights_dir) for name in selected}
