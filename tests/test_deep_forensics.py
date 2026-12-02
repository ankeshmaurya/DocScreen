"""CPU smoke tests for deep forensic training and inference."""

from pathlib import Path

import numpy as np

from docscreen.data.manifest import ManifestRecord, write_manifest
from docscreen.forensics.infer import infer
from docscreen.forensics.train import train


def test_one_epoch_cpu_training_and_inference(tmp_path: Path) -> None:
    records = []
    for index in range(2):
        image_path = tmp_path / f"image{index}.npy"
        mask_path = tmp_path / f"mask{index}.npy"
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        image[8:24, 8:24] = 100 + index * 100
        mask = np.zeros((32, 32), dtype=np.uint8)
        if index:
            mask[8:24, 8:24] = 1
        np.save(image_path, image)
        np.save(mask_path, mask)
        records.append(
            ManifestRecord(
                str(image_path),
                "pan",
                "forged" if index else "genuine",
                "splice" if index else "none",
                "synthetic",
                str(mask_path),
                "train",
                f"group{index}",
            )
        )
    manifest = tmp_path / "split.csv"
    write_manifest(records, manifest)
    checkpoint = tmp_path / "model.pt"
    assert train(
        manifest, checkpoint, epochs=1, batch_size=1, device="cpu", image_size=(32, 32)
    ).exists()
    heatmap, score = infer(records[1].path, checkpoint, device="cpu")
    assert heatmap.shape == (32, 32)
    assert 0.0 <= score <= 1.0
