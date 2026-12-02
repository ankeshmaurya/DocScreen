"""Inference and temperature calibration for deep forensics."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from docscreen.data.loaders import _read_image
from docscreen.forensics.deep import TamperUNet, model_input


def calibrate_temperature(
    model: TamperUNet,
    loader: torch.utils.data.DataLoader,
    device: str = "cpu",
) -> float:
    """Fit scalar temperature by minimizing image-level validation NLL."""
    target_device = torch.device(device)
    model.eval()
    logits, labels = [], []
    with torch.no_grad():
        for batch in loader:
            _, image_logits = model(batch["image"].to(target_device))
            logits.append(image_logits[:, 0].cpu())
            labels.append(batch["label"].cpu())
    if not logits:
        return 1.0
    all_logits = torch.cat(logits)
    all_labels = torch.cat(labels)
    log_temperature = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=25)
    criterion = nn.BCEWithLogitsLoss()

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = criterion(all_logits / log_temperature.exp(), all_labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.exp().detach())


def infer(
    image: np.ndarray | str | Path,
    checkpoint: str | Path,
    *,
    device: str = "cpu",
    temperature: float | None = None,
) -> tuple[np.ndarray, float]:
    """Return a tamper heatmap and temperature-calibrated image score."""
    if not isinstance(image, np.ndarray):
        image = _read_image(Path(image))
    data = torch.load(checkpoint, map_location=device, weights_only=False)
    model = TamperUNet(use_smp=data.get("backend", "smp") != "native").to(device)
    model.load_state_dict(data["model"] if "model" in data else data)
    model.eval()
    selected_temperature = temperature or float(data.get("temperature", 1.0))
    image_size = tuple(data.get("image_size", (128, 128)))
    with torch.no_grad():
        mask_logits, image_logits = model(model_input(image, image_size).unsqueeze(0).to(device))
        heatmap = torch.sigmoid(mask_logits[0, 0]).cpu().numpy()
        score = float(torch.sigmoid(image_logits[0, 0] / max(selected_temperature, 1e-6)).cpu())
    return heatmap, score
