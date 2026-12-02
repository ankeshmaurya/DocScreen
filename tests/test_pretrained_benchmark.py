import csv

import numpy as np

from docscreen.data.manifest import ManifestRecord, write_manifest
from docscreen.experiments.pretrained_benchmark import _binary_metrics, run_benchmark


def test_binary_metrics_return_expected_ranking() -> None:
    metrics = _binary_metrics(np.array([False, True]), np.array([0.1, 0.9]))

    assert metrics["image_auroc"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["fpr"] == 0.0


def test_benchmark_writes_unavailable_model_results(tmp_path) -> None:
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    clean = tmp_path / "clean.npy"
    forged = tmp_path / "forged.npy"
    mask = tmp_path / "mask.npy"
    np.save(clean, image)
    np.save(forged, image)
    np.save(mask, np.pad(np.ones((4, 4), dtype=np.uint8), 4))
    manifest = tmp_path / "manifest.csv"
    write_manifest(
        [
            ManifestRecord(str(clean), "pan", "genuine", "none", "synthetic"),
            ManifestRecord(
                str(forged), "pan", "forged", "splice", "synthetic", str(mask)
            ),
        ],
        manifest,
    )

    output = run_benchmark(
        manifest,
        output_dir=tmp_path / "results",
        bootstrap_samples=20,
        seed=7,
    )

    with output.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert output.name == "metrics.csv"
    assert rows
    assert {"unet", "trufor", "ngiml"} <= {row["model"] for row in rows}
    assert (tmp_path / "results" / "summary.md").is_file()
