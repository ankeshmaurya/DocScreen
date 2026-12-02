"""Fixture-backed tests for manifests, loaders, protocols, and statistics."""

import json
from pathlib import Path

import numpy as np

from docscreen.data.loaders import IDNetAdapter, ManifestDataset
from docscreen.data.manifest import ManifestRecord, read_manifest, write_manifest
from docscreen.data.splits import (
    leave_attack_out,
    leave_document_type_out,
    random_stratified,
    synthetic_train_real_test,
)
from docscreen.data.stats import write_statistics


def _records(tmp_path: Path) -> list[ManifestRecord]:
    records = []
    for index, (doc_type, label, attack, source) in enumerate(
        [
            ("pan", "genuine", "none", "synthetic"),
            ("pan", "forged", "text_replace", "synthetic"),
            ("passport", "genuine", "none", "real"),
            ("passport", "forged", "splice", "real"),
        ]
    ):
        path = tmp_path / f"doc{index}__sample.npy"
        np.save(path, np.full((2, 2, 3), index, dtype=np.uint8))
        records.append(
            ManifestRecord(str(path), doc_type, label, attack, source, group_id=f"doc{index}")
        )
    return records


def test_manifest_roundtrip_and_dataset(tmp_path: Path) -> None:
    records = _records(tmp_path)
    manifest = tmp_path / "manifest.csv"
    write_manifest(records, manifest)
    loaded = read_manifest(manifest)
    sample = ManifestDataset(loaded, transform=lambda image: image + 1)[0]
    assert len(loaded) == 4
    assert sample["image"].shape == (2, 2, 3)
    assert sample["target"] == 0


def test_idnet_adapter_uses_configured_layout(tmp_path: Path) -> None:
    root = tmp_path / "idnet"
    (root / "authentic" / "pan").mkdir(parents=True)
    (root / "tampered" / "pan").mkdir(parents=True)
    np.save(root / "authentic" / "pan" / "a.npy", np.zeros((1, 1)))
    np.save(root / "tampered" / "pan" / "b__text_replace.npy", np.zeros((1, 1)))
    records = IDNetAdapter({"genuine": "authentic", "forged": "tampered"}).build(root)
    assert {record.label for record in records} == {"genuine", "forged"}
    assert (
        next(record for record in records if record.label == "forged").attack_type == "text_replace"
    )


def _split_records(path: Path) -> list[ManifestRecord]:
    return read_manifest(path)


def test_split_protocols_are_group_safe(tmp_path: Path) -> None:
    records = _records(tmp_path)
    for name, builder in (
        ("random", lambda output: random_stratified(records, output, test_size=0.5)),
        ("type", lambda output: leave_document_type_out(records, output, "pan")),
        ("attack", lambda output: leave_attack_out(records, output, "splice")),
        ("domain", lambda output: synthetic_train_real_test(records, output)),
    ):
        output = tmp_path / f"{name}.csv"
        builder(output)
        split = _split_records(output)
        train = {record.group_id for record in split if record.split == "train"}
        test = {record.group_id for record in split if record.split == "test"}
        assert not train & test
        assert train | test == {record.group_id for record in records}
    assert {r.doc_type for r in _split_records(tmp_path / "type.csv") if r.split == "test"} == {
        "pan"
    }
    assert {r.source for r in _split_records(tmp_path / "domain.csv") if r.split == "test"} == {
        "real"
    }


def test_statistics_report(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    write_manifest(_records(tmp_path), manifest)
    output = tmp_path / "results" / "dataset_stats.json"
    report = write_statistics(manifest, output)
    assert report["doc_type"]["pan"] == 2
    assert json.loads(output.read_text())["source"]["real"] == 2
