"""Train the small presentation-attack CNN on simulator-generated images."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np

from docscreen.data.degrade import photocopy, printed_rephotographed, screen_capture
from docscreen.presentation.detection import SmallPresentationCNN


def train_presentation_model(
    genuine_images: Iterable[np.ndarray],
    output: str | Path,
    *,
    epochs: int = 2,
    seed: int = 42,
) -> Path:
    """Train a compact binary CNN using screen/print simulators."""
    try:
        import torch
        from torch import nn
    except ImportError as error:
        raise RuntimeError("Torch is required to train the presentation CNN") from error
    torch.manual_seed(seed)
    samples: list[np.ndarray] = []
    labels: list[float] = []
    for index, image in enumerate(genuine_images):
        samples.append(_tensor_image(image))
        labels.append(0.0)
        for transformed in (
            screen_capture(
                image,
                0.8,
            ),
            photocopy(image, 0.8, seed + index),
            printed_rephotographed(image, 0.8, seed + index),
        ):
            samples.append(_tensor_image(transformed))
            labels.append(1.0)
    if not samples:
        raise ValueError("at least one genuine image is required")
    model = SmallPresentationCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()
    inputs = torch.from_numpy(np.stack(samples))
    targets = torch.tensor(labels, dtype=torch.float32)
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(inputs), targets)
        loss.backward()
        optimizer.step()
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "image_size": [64, 64]}, output_path)
    return output_path


def _tensor_image(image: np.ndarray) -> np.ndarray:
    value = cv2.resize(np.asarray(image)[:, :, :3], (64, 64)).astype(np.float32) / 255
    return np.transpose(value, (2, 0, 1))


def main() -> None:
    """Train from a directory of genuine image files."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/presentation_cnn.pt"))
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    images = [
        cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        for path in args.images.glob("*")
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"} and cv2.imread(str(path)) is not None
    ]
    train_presentation_model(images, args.output, epochs=args.epochs)


if __name__ == "__main__":
    main()
