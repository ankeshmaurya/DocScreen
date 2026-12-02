"""Fine-tuned image classifier baselines with an optional torchvision backend."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from docscreen.baselines.base import (
    Baseline,
    BaselineStats,
    load_image,
    records_from_manifest,
)

try:
    import torch
    from torch import Tensor, nn
    from torch.utils.data import DataLoader, Dataset
except ImportError as error:  # pragma: no cover - package dependency in production
    raise RuntimeError("torch is required for image classifier baselines") from error


class _FallbackClassifier(nn.Module):
    """Small deterministic fallback used when torchvision is unavailable."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(width, width * 2, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(width * 2, 1)

    def forward(self, value: Tensor) -> Tensor:
        return self.classifier(self.features(value).flatten(1)).squeeze(1)


class _ImageDataset(Dataset[tuple[Tensor, Tensor]]):
    """Manifest dataset using the shared deterministic augmentation policy."""

    def __init__(self, records: list[Any], image_size: int, augment: bool) -> None:
        self.records = records
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        image = load_image(self.records[index].path)
        image = _prepare_image(image, self.image_size, self.augment, index)
        target = float(self.records[index].label == "forged")
        return torch.from_numpy(image.transpose(2, 0, 1)).float(), torch.tensor(target)


def _prepare_image(image: np.ndarray, size: int, augment: bool, index: int) -> np.ndarray:
    """Resize and apply the same lightweight augmentation to every vision baseline."""
    import cv2

    result = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    if augment and index % 2:
        result = result[:, ::-1]
    if augment and index % 3 == 0:
        result = np.clip(result.astype(np.float32) * 0.95 + 4.0, 0, 255).astype(np.uint8)
    return result.transpose(1, 0, 2).transpose(1, 0, 2) / 255.0


def _build_model(name: str) -> nn.Module:
    """Build a pretrained-architecture-compatible model without downloading weights."""
    try:
        from torchvision import models
    except ImportError:
        return _FallbackClassifier(16 if name == "resnet50" else 12)
    if name == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 1)
    elif name == "mobilenet_v2":
        model = models.mobilenet_v2(weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
    else:
        raise ValueError(f"unknown vision baseline: {name}")
    return model


def _freeze_batch_norm(module: nn.Module) -> None:
    """Keep batch-normalization stable for batch-size-one smoke datasets."""
    for child in module.modules():
        if isinstance(child, nn.modules.batchnorm._BatchNorm):
            child.eval()


class VisionClassifier(Baseline):
    """Fine-tuned binary classifier for the ResNet50 or MobileNetV2 baseline."""

    def __init__(
        self,
        architecture: str,
        *,
        image_size: int = 64,
        epochs: int = 1,
        batch_size: int = 4,
        learning_rate: float = 1e-3,
        seed: int = 42,
        device: str = "cpu",
        pretrained_weights: str | Path | None = None,
    ) -> None:
        if architecture not in {"resnet50", "mobilenet_v2"}:
            raise ValueError("architecture must be resnet50 or mobilenet_v2")
        torch.manual_seed(seed)
        self.architecture = architecture
        self.image_size = image_size
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.device = torch.device(device)
        self.model = _build_model(architecture).to(self.device)
        if pretrained_weights is not None:
            _load_pretrained_weights(self.model, Path(pretrained_weights))
        self.stats = BaselineStats(_model_size(self.model), 0.0)

    def fit(self, manifest_train: str | Path | Iterable[Any]) -> VisionClassifier:
        records = records_from_manifest(manifest_train)
        if not records:
            raise ValueError("training manifest must contain at least one record")
        loader = DataLoader(
            _ImageDataset(records, self.image_size, augment=True),
            batch_size=max(1, self.batch_size),
            shuffle=True,
        )
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        loss_fn = nn.BCEWithLogitsLoss()
        self.model.train()
        for _ in range(max(1, self.epochs)):
            _freeze_batch_norm(self.model)
            for images, targets in loader:
                optimizer.zero_grad()
                loss = loss_fn(self.model(images.to(self.device)), targets.to(self.device))
                loss.backward()
                optimizer.step()
        self.stats = BaselineStats(_model_size(self.model), self.inference_time_ms)
        return self

    def predict_proba(self, images: Iterable[str | Path | np.ndarray]) -> np.ndarray:
        values = list(images)
        self.model.eval()

        def predict(items: list[str | Path | np.ndarray]) -> np.ndarray:
            if not items:
                return np.empty(0, dtype=np.float64)
            batch = np.stack(
                [
                    _prepare_image(load_image(item), self.image_size, False, index)
                    for index, item in enumerate(items)
                ]
            )
            with torch.no_grad():
                logits = self.model(
                    torch.from_numpy(batch.transpose(0, 3, 1, 2)).float().to(self.device)
                )
            return torch.sigmoid(logits).cpu().numpy()

        return self._measure_prediction(values, predict)


def _model_size(model: nn.Module) -> float:
    """Estimate the serialized parameter size in megabytes."""
    return sum(parameter.numel() * parameter.element_size() for parameter in model.parameters()) / (
        1024**2
    )


def _load_pretrained_weights(model: nn.Module, path: Path) -> None:
    """Load compatible local ImageNet weights without fetching them."""
    if not path.is_file():
        raise FileNotFoundError(f"pretrained weights do not exist: {path}")
    if isinstance(model, _FallbackClassifier):
        raise RuntimeError("local torchvision weights require torchvision to be installed")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            nested = checkpoint.get(key)
            if isinstance(nested, dict):
                checkpoint = nested
                break
    if not isinstance(checkpoint, dict):
        raise ValueError(f"unsupported pretrained checkpoint format: {path}")
    model_state = model.state_dict()
    compatible = {
        str(key).removeprefix("module."): value
        for key, value in checkpoint.items()
        if str(key).removeprefix("module.") in model_state
        and getattr(value, "shape", None) == model_state[str(key).removeprefix("module.")].shape
    }
    if not compatible:
        raise ValueError(f"checkpoint contains no compatible model weights: {path}")
    model.load_state_dict(compatible, strict=False)


class ResNetClassifier(VisionClassifier):
    """ResNet50 binary classifier baseline."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__("resnet50", **kwargs)


class MobileNetClassifier(VisionClassifier):
    """MobileNetV2 binary classifier baseline."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__("mobilenet_v2", **kwargs)
