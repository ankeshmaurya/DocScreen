import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from docscreen.data.manifest import ManifestRecord
from docscreen.experiments.ai_edit_detection import (
    GENERATOR_MODELS,
    _bootstrap_ci,
    _read_manifest,
    _verified_checkpoint,
    run_ai_edit_detection,
)


def _write_dataset(root: Path, cards_per_generator: int = 3) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    regions = ("portrait", "background", "seal", "ghost_image")
    for generator_id in ("A", "B"):
        model = GENERATOR_MODELS[generator_id]
        for card_index in range(cards_per_generator):
            group_id = f"generator-{generator_id}-{card_index}"
            doc_type = ("pan", "passport", "aadhaar")[card_index % 3]
            image = np.full((128, 160, 3), 80 + card_index * 25, dtype=np.uint8)
            card_dir = root / generator_id / group_id
            card_dir.mkdir(parents=True)
            clean_path = card_dir / "genuine.png"
            mask_path = card_dir / "genuine_mask.png"
            Image.fromarray(image).save(clean_path)
            Image.fromarray(np.zeros(image.shape[:2], dtype=np.uint8)).save(mask_path)
            common = {
                "doc_type": doc_type,
                "source": "synthetic",
                "group_id": group_id,
                "generator_id": generator_id,
                "model_id": model["model_id"],
                "model_revision": model["revision"],
                "model_license": model["license"],
                "diffusers_version": "fixture",
                "torch_version": "fixture",
            }
            rows.append(
                {
                    **common,
                    "path": str(clean_path.relative_to(root)),
                    "mask_path": str(mask_path.relative_to(root)),
                    "label": "genuine",
                    "attack_type": "none",
                    "seed": str(1000 + card_index + (generator_id == "B") * 100),
                    "edit_region": "none",
                    "prompt": "",
                }
            )
            for region_index, region in enumerate(regions):
                edited = image.copy()
                y0 = 20 + region_index * 20
                x0 = 20 + region_index * 25
                edited[y0 : y0 + 32, x0 : x0 + 32] = 230
                mask = np.zeros(image.shape[:2], dtype=np.uint8)
                mask[y0 : y0 + 32, x0 : x0 + 32] = 255
                image_file = card_dir / f"ai_edit_{region}.png"
                mask_file = card_dir / f"ai_edit_{region}_mask.png"
                Image.fromarray(edited).save(image_file)
                Image.fromarray(mask).save(mask_file)
                rows.append(
                    {
                        **common,
                        "path": str(image_file.relative_to(root)),
                        "mask_path": str(mask_file.relative_to(root)),
                        "label": "forged",
                        "attack_type": "ai_edit",
                        "seed": str(2000 + card_index * 10 + region_index),
                        "edit_region": region,
                        "prompt": f"fictional synthetic {region} edit",
                    }
                )
    with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root / "generator_provenance.json").write_text(
        json.dumps(
            {"data_source": "procedural synthetic documents only; no real identity documents"}
        ),
        encoding="utf-8",
    )
    return root / "manifest.csv"


def test_loader_checks_pinned_models_masks_and_source_document_groups(tmp_path: Path) -> None:
    manifest = _write_dataset(tmp_path / "synthetic-edits")

    examples = _read_manifest(manifest)

    assert len(examples) == 30
    assert {item.generator_id for item in examples} == {"A", "B"}
    assert {item.record.attack_type for item in examples} == {"none", "ai_edit"}
    assert all(item.mask.shape == item.image.shape[:2] for item in examples)


def test_loader_rejects_source_group_shared_between_generators(tmp_path: Path) -> None:
    manifest = _write_dataset(tmp_path / "leaking")
    rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
    for row in rows:
        if row["generator_id"] == "B":
            row["group_id"] = "generator-A-0"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="crosses generator sets"):
        _read_manifest(manifest)


def test_loader_rejects_non_synthetic_source_rows(tmp_path: Path) -> None:
    manifest = _write_dataset(tmp_path / "real-source")
    rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
    rows[0]["source"] = "real"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="must be marked synthetic"):
        _read_manifest(manifest)


def test_verified_optional_checkpoint_requires_matching_hash_and_consent(tmp_path: Path) -> None:
    weights = tmp_path / "checkpoint.bin"
    weights.write_bytes(b"synthetic-test-checkpoint")
    provenance = tmp_path / "checkpoint.json"
    provenance.write_text(
        json.dumps(
            {
                "source": "fixture",
                "version": "fixture-v1",
                "license": "test-only",
                "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
            }
        ),
        encoding="utf-8",
    )

    assert _verified_checkpoint(weights, provenance, license_accepted=False)[0] is None
    checked, status = _verified_checkpoint(weights, provenance, license_accepted=True)
    assert checked == weights
    assert status == "verified local checkpoint"
    provenance.write_text(
        json.dumps(
            {
                "source": "fixture",
                "version": "fixture-v1",
                "license": "test-only",
                "sha256": "0" * 64,
            }
        ),
        encoding="utf-8",
    )
    assert _verified_checkpoint(weights, provenance, license_accepted=True)[0] is None


def test_source_document_bootstrap_and_missing_inputs_are_honest(tmp_path: Path) -> None:
    records = [
        ManifestRecord("a.png", "pan", "genuine", "none", "synthetic", group_id="card-a"),
        ManifestRecord("b.png", "pan", "forged", "ai_edit", "synthetic", group_id="card-a"),
        ManifestRecord("c.png", "pan", "genuine", "none", "synthetic", group_id="card-b"),
        ManifestRecord("d.png", "pan", "forged", "ai_edit", "synthetic", group_id="card-b"),
    ]
    heatmaps = [np.zeros((4, 4), dtype=np.float32), np.eye(4), np.zeros((4, 4)), np.eye(4)]
    masks = [np.zeros((4, 4), dtype=np.uint8), np.eye(4), np.zeros((4, 4)), np.eye(4)]
    scores = np.asarray([0.1, 0.9, 0.2, 0.8])

    low, high, valid = _bootstrap_ci(
        records, scores, heatmaps, masks, 0.5, "auroc", seed=4, samples=20
    )
    output = run_ai_edit_detection(
        tmp_path / "missing.csv",
        output_dir=tmp_path / "results",
    )

    summary = (output / "summary.md").read_text(encoding="utf-8")
    assert low == pytest.approx(1.0)
    assert high == pytest.approx(1.0)
    assert valid == 20
    assert "not yet run" in summary
    assert not list(output.glob("*.csv"))


def test_tiny_local_run_writes_all_protocols_and_card_bootstrap_metrics(
    tmp_path: Path,
) -> None:
    pytest.importorskip("sklearn")
    manifest = _write_dataset(tmp_path / "synthetic-edits", cards_per_generator=3)

    output = run_ai_edit_detection(
        manifest,
        output_dir=tmp_path / "results",
        seed=11,
        bootstrap_samples=5,
        classical_cards=3,
        trees=3,
    )

    with (output / "ai_edit_detection_metrics.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))
    protocols = {row["protocol"] for row in rows}
    assert {
        "in_distribution_generator_A",
        "unseen_generator_B",
        "unseen_attack_class_ai_edit",
        "unseen_generator_B_robustness",
    }.issubset(protocols)
    assert {row["evaluation_set"] for row in rows} >= {
        "generator_A_test",
        "generator_B_test",
        "generator_A_ai_edit_test",
        "generator_B_jpeg",
        "generator_B_resize",
        "generator_B_print_scan",
    }
    assert all(int(row["n_source_documents"]) > 0 for row in rows)
    assert all(row["auroc_ci_low"] != "" and row["pixel_auroc_ci_high"] != "" for row in rows)
    assert (output / "ai_edit_detection_provenance.csv").is_file()
    assert "Status: results available" in (output / "summary.md").read_text(encoding="utf-8")
