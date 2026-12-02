"""Deep tamper segmentation with RGB plus noise-residual channels."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import torch
    from torch import Tensor, nn
    from torch.utils.data import Dataset
except ImportError as error:  # pragma: no cover - optional ML surface
    raise RuntimeError("Install the ml extra to use deep forensics") from error

from docscreen.core.base import EvidenceModule, timed
from docscreen.core.schemas import ModuleResult, Region


def residual_stack(image: np.ndarray) -> np.ndarray:
    """Create three normalized high-pass residual channels."""
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError("image must have shape (height, width, channels)")
    array = array[:, :, :3].astype(np.float32)
    if array.max(initial=0) > 1.0:
        array /= 255.0
    residuals = []
    for channel in range(3):
        smooth = cv2.GaussianBlur(array[:, :, channel], (0, 0), 1.2)
        residuals.append(array[:, :, channel] - smooth)
    return np.stack(residuals, axis=0).astype(np.float32)


def model_input(image: np.ndarray, size: tuple[int, int] = (128, 128)) -> Tensor:
    """Convert an RGB image into a six-channel model tensor."""
    array = _rgb(image)
    height, width = size
    array = (
        cv2.resize(array, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    )
    residual = residual_stack(array)
    rgb = np.transpose(array, (2, 0, 1))
    return torch.from_numpy(np.concatenate([rgb, residual], axis=0))


class _ConvBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, padding=1),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, 3, padding=1),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.layers(value)


class _NativeUNet(nn.Module):
    def __init__(self, channels: tuple[int, ...] = (16, 32, 64)) -> None:
        super().__init__()
        self.down = nn.ModuleList()
        input_channels = 6
        for output_channels in channels:
            self.down.append(_ConvBlock(input_channels, output_channels))
            input_channels = output_channels
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList()
        for index in range(len(channels) - 1, 0, -1):
            self.up.append(
                nn.ModuleDict(
                    {
                        "conv": _ConvBlock(channels[index - 1] * 2, channels[index - 1]),
                        "up": nn.ConvTranspose2d(channels[index], channels[index - 1], 2, stride=2),
                    }
                )
            )
        self.mask = nn.Conv2d(channels[0], 1, 1)
        self.image_head = nn.Linear(channels[-1], 1)

    def forward(self, value: Tensor) -> tuple[Tensor, Tensor]:
        skips = []
        current = value
        for block in self.down:
            current = block(current)
            skips.append(current)
            current = self.pool(current)
        image_logit = self.image_head(current.mean(dim=(2, 3)))
        for index, block in enumerate(self.up):
            current = block["up"](current)
            skip = skips[-index - 2]
            if current.shape[-2:] != skip.shape[-2:]:
                current = nn.functional.interpolate(
                    current, size=skip.shape[-2:], mode="bilinear", align_corners=False
                )
            current = block["conv"](torch.cat([current, skip], dim=1))
        return self.mask(current), image_logit


class TamperUNet(nn.Module):
    """Six-channel tamper U-Net with mask and image-level outputs."""

    def __init__(
        self,
        encoder_name: str = "timm-efficientnet-b0",
        use_smp: bool = True,
    ) -> None:
        super().__init__()
        self.backend = "native"
        if use_smp:
            try:
                import segmentation_models_pytorch as smp

                self.segmentation = smp.Unet(
                    encoder_name=encoder_name,
                    encoder_weights=None,
                    in_channels=6,
                    classes=1,
                )
                self.image_head = nn.Linear(1, 1)
                self.backend = "smp"
            except ImportError:
                self.segmentation = None
        if self.backend == "native":
            self.segmentation = _NativeUNet()

    def forward(self, value: Tensor) -> tuple[Tensor, Tensor]:
        if self.backend == "smp":
            mask_logit = self.segmentation(value)
            image_logit = self.image_head(mask_logit.mean(dim=(2, 3)))
            return mask_logit, image_logit
        return self.segmentation(value)


class MaskManifestDataset(Dataset):
    """Dataset returning six-channel tensors, masks, and image labels."""

    def __init__(
        self, records: list[Any], image_size: tuple[int, int] = (128, 128), augment: bool = False
    ) -> None:
        self.records = records
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        from docscreen.data.loaders import _read_image

        record = self.records[index]
        image = _read_image(Path(record.path))
        mask = _read_mask(record.mask_path, image.shape[:2])
        if self.augment:
            image, mask = augment_capture(image, mask, seed=index)
        tensor = model_input(image, self.image_size)
        resized_mask = cv2.resize(mask, self.image_size[::-1], interpolation=cv2.INTER_NEAREST)
        return {
            "image": tensor,
            "mask": torch.from_numpy(resized_mask[None].astype(np.float32)),
            "label": torch.tensor(float(record.label == "forged"), dtype=torch.float32),
        }


def augment_capture(
    image: np.ndarray, mask: np.ndarray, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Apply deterministic lightweight blur, JPEG, lighting, or perspective augmentation."""
    rng = np.random.default_rng(seed)
    choice = int(rng.integers(4))
    if choice == 0:
        image = cv2.GaussianBlur(image, (3, 3), 0)
    elif choice == 1:
        image = np.clip(image.astype(np.float32) * float(rng.uniform(0.75, 1.2)), 0, 255).astype(
            np.uint8
        )
    elif choice == 2:
        quality = int(rng.integers(35, 90))
        _, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    else:
        height, width = image.shape[:2]
        offset = max(1.0, min(height, width) * 0.04)
        source = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
        target = np.float32(
            [[offset, 0], [width - offset, offset], [width, height - offset], [0, height]]
        )
        matrix = cv2.getPerspectiveTransform(source, target)
        image = cv2.warpPerspective(image, matrix, (width, height))
        mask = cv2.warpPerspective(mask, matrix, (width, height), flags=cv2.INTER_NEAREST)
    return image, mask


def dice_loss(logits: Tensor, target: Tensor, smooth: float = 1.0) -> Tensor:
    """Compute soft Dice loss."""
    probabilities = torch.sigmoid(logits)
    intersection = (probabilities * target).sum()
    return 1 - (2 * intersection + smooth) / (probabilities.sum() + target.sum() + smooth)


def _rgb(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError("image must have shape (height, width, channels)")
    return np.clip(array[:, :, :3], 0, 255).astype(np.uint8)


def _read_mask(path: str, shape: tuple[int, int]) -> np.ndarray:
    if not path:
        return np.zeros(shape, dtype=np.uint8)
    if Path(path).suffix.lower() == ".npy":
        mask = np.load(path)
        return (
            cv2.resize(
                (mask > 0).astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST
            )
            > 0
        ).astype(np.uint8)
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return np.zeros(shape, dtype=np.uint8)
    return (cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0).astype(
        np.uint8
    )


def _regions(heatmap: np.ndarray) -> list[Region]:
    threshold = float(np.quantile(heatmap, 0.98))
    binary = (heatmap >= max(threshold, 0.5)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    regions = []
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        if area < 4:
            continue
        regions.append(
            Region(
                float(x),
                float(y),
                float(width),
                float(height),
                float(heatmap[labels == index].mean()),
                "deep tamper",
            )
        )
    return regions[:20]


class DeepForensicsModule(EvidenceModule):
    """Load a trained TamperUNet checkpoint and run inference in the pipeline."""

    name = "deep_forensics"

    def __init__(
        self, checkpoint: str | Path, device: str = "cpu", temperature: float = 1.0
    ) -> None:
        self.device = torch.device(device)
        self.model = TamperUNet()
        checkpoint_data = torch.load(checkpoint, map_location=self.device, weights_only=False)
        self.model.load_state_dict(
            checkpoint_data["model"] if "model" in checkpoint_data else checkpoint_data
        )
        self.model.to(self.device).eval()
        self.temperature = max(float(temperature), 1e-6)

    @timed
    def run(self, image: np.ndarray, context: Mapping[str, Any]) -> ModuleResult:
        """Return calibrated image score and predicted tamper heatmap."""
        with torch.no_grad():
            image_size = tuple(context.get("image_size", (128, 128)))
            mask_logits, image_logit = self.model(
                model_input(image, image_size).unsqueeze(0).to(self.device)
            )
            heatmap = torch.sigmoid(mask_logits[0, 0]).cpu().numpy()
            score = float(torch.sigmoid(image_logit[0, 0] / self.temperature).cpu())
        return ModuleResult(self.name, score, 0.8, heatmap=heatmap, regions=_regions(heatmap))
