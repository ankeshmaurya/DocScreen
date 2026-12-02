"""Train the deep tamper model on a manifest split."""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from docscreen.data.manifest import read_manifest
from docscreen.forensics.deep import MaskManifestDataset, TamperUNet, dice_loss

logger = logging.getLogger(__name__)


def train(
    manifest: str | Path,
    output: str | Path,
    *,
    epochs: int = 10,
    batch_size: int = 4,
    learning_rate: float = 1e-3,
    image_size: tuple[int, int] = (128, 128),
    device: str = "cpu",
    patience: int = 3,
    seed: int = 42,
) -> Path:
    """Train with BCE+Dice mask loss and image-level BCE loss."""
    torch.manual_seed(seed)
    records = read_manifest(manifest)
    train_records = [record for record in records if record.split == "train"]
    validation_records = [record for record in records if record.split in {"val", "validation"}]
    if not train_records:
        train_records = records
    if not validation_records:
        validation_records = train_records
    loader = DataLoader(
        MaskManifestDataset(train_records, image_size, augment=True),
        batch_size=batch_size,
        shuffle=True,
    )
    validation_loader = DataLoader(
        MaskManifestDataset(validation_records, image_size), batch_size=batch_size
    )
    target_device = torch.device(device)
    # EfficientNet encoders collapse 32x32 smoke fixtures to 1x1. Their
    # BatchNorm layers cannot train with batch size one at that resolution.
    use_smp = min(image_size) >= 64
    model = TamperUNet(use_smp=use_smp).to(target_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scaler = GradScaler(enabled=target_device.type == "cuda")
    bce = nn.BCEWithLogitsLoss()
    best_loss = float("inf")
    stale_epochs = 0
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    logs: list[dict[str, float]] = []
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            images = batch["image"].to(target_device)
            masks = batch["mask"].to(target_device)
            labels = batch["label"].to(target_device)
            with autocast(enabled=target_device.type == "cuda"):
                mask_logits, image_logits = model(images)
                loss = (
                    bce(mask_logits, masks)
                    + dice_loss(mask_logits, masks)
                    + bce(image_logits[:, 0], labels)
                )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.detach()) * images.shape[0]
        validation_loss = _evaluate(model, validation_loader, target_device, bce)
        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss / max(len(train_records), 1),
            "validation_loss": validation_loss,
        }
        logs.append(row)
        logger.info(
            "epoch=%d train_loss=%.4f validation_loss=%.4f",
            epoch + 1,
            row["train_loss"],
            validation_loss,
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            stale_epochs = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "temperature": 1.0,
                    "config": row,
                    "image_size": list(image_size),
                    "backend": model.backend,
                },
                output_path,
            )
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break
    output_path.with_suffix(".json").write_text(json.dumps(logs, indent=2), encoding="utf-8")
    checkpoint = torch.load(output_path, map_location=target_device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    checkpoint["temperature"] = calibrate_model_temperature(model, validation_loader, target_device)
    torch.save(checkpoint, output_path)
    return output_path


def _evaluate(model: TamperUNet, loader: DataLoader, device: torch.device, bce: nn.Module) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for batch in loader:
            masks = batch["mask"].to(device)
            labels = batch["label"].to(device)
            mask_logits, image_logits = model(batch["image"].to(device))
            loss = (
                bce(mask_logits, masks)
                + dice_loss(mask_logits, masks)
                + bce(image_logits[:, 0], labels)
            )
            total += float(loss) * masks.shape[0]
            count += masks.shape[0]
    return total / max(count, 1)


def calibrate_model_temperature(
    model: TamperUNet, loader: DataLoader, device: torch.device
) -> float:
    """Fit a scalar temperature on validation logits."""
    model.eval()
    logits, labels = [], []
    with torch.no_grad():
        for batch in loader:
            _, image_logits = model(batch["image"].to(device))
            logits.append(image_logits[:, 0].cpu())
            labels.append(batch["label"].cpu())
    if not logits:
        return 1.0
    logits_tensor = torch.cat(logits)
    labels_tensor = torch.cat(labels)
    log_temperature = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=25)
    criterion = nn.BCEWithLogitsLoss()

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = criterion(logits_tensor / log_temperature.exp(), labels_tensor)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.exp().detach())


def main() -> None:
    """Run training from a YAML config and explicit split manifest."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", required=True, help="Protocol split manifest to train on")
    parser.add_argument("--output", default="results/deep_forensics.pt")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    config: dict[str, Any] = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    training = config.get("deep_forensics", {})
    train(
        args.split,
        args.output,
        epochs=args.epochs or int(training.get("epochs", 10)),
        batch_size=int(training.get("batch_size", 4)),
        learning_rate=float(training.get("learning_rate", 1e-3)),
        device=args.device,
        patience=int(training.get("patience", 3)),
        seed=int(config.get("seed", 42)),
    )


if __name__ == "__main__":
    main()
