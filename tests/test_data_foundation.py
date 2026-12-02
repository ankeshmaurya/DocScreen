"""Small-fixture tests for local dataset adapters and evaluation-data scripts."""

import csv
import sys
from collections import Counter
from pathlib import Path

import pytest
from PIL import Image

from docscreen.data.adapters.idnet import IDNetAdapter
from docscreen.data.adapters.midv2020 import MIDV2020Adapter
from docscreen.data.manifest import ManifestRecord, read_manifest, write_manifest
from docscreen.data.splits import (
    assert_no_group_leakage,
    leave_attack_out,
    leave_location_out,
    random_stratified,
)
from scripts.build_manifest import main as build_manifest_main
from scripts.ingest_real import ingest
from scripts.make_printable_mock_cards import generate_print_sheets
from scripts.make_splits import main as make_splits_main


def _image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 6), color="white").save(path)


def test_mock_card_sheets_write_seeded_inventory_and_a4_pages(tmp_path: Path) -> None:
    output = tmp_path / "printable"
    capture_sheet = tmp_path / "real" / "capture_sheet.csv"
    rows = generate_print_sheets(2, output, capture_sheet, seed=17, forged_fraction=0.5, dpi=36)

    assert Counter((row["doc_type"], row["label"]) for row in rows) == Counter(
        {(doc_type, "genuine"): 2 for doc_type in ("aadhaar", "pan", "passport", "driving_licence")}
        | {
            (doc_type, "forged"): 1
            for doc_type in ("aadhaar", "pan", "passport", "driving_licence")
        }
    )
    with capture_sheet.open(newline="", encoding="utf-8") as handle:
        saved = list(csv.DictReader(handle))
    assert saved == rows
    assert len(list(output.glob("mock_cards_*.png"))) == 2
    with Image.open(output / "mock_cards_001.png") as page:
        assert page.size == (298, 421)
    assert all(
        (output / f"{row['doc_type']}_{row['card_id']}_{row['label']}.png").is_file()
        for row in rows
    )
    assert all(int(row["seed"]) > 17 for row in rows)


def test_ingest_real_capture_metadata_and_idempotence(tmp_path: Path) -> None:
    captures = tmp_path / "real"
    capture = captures / "pan_001_genuine_none_flat.jpg"
    _image(capture)
    metadata = tmp_path / "capture_metadata.csv"
    metadata.write_text(
        "filename,card_id,device,condition,lighting,distance\n"
        "pan_001_genuine_none_flat.jpg,001,phone-x,flat,daylight,30cm\n",
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.csv"

    assert ingest(captures, manifest, metadata) == 1
    record = read_manifest(manifest)[0]
    assert record.source == "real"
    assert record.group_id == "real-pan-001"
    assert (record.device, record.condition, record.lighting, record.distance) == (
        "phone-x",
        "flat",
        "daylight",
        "30cm",
    )
    assert ingest(captures, manifest, metadata) == 0
    assert len(read_manifest(manifest)) == 1


def test_ingest_fails_for_missing_capture_metadata(tmp_path: Path) -> None:
    captures = tmp_path / "real"
    _image(captures / "pan_001_genuine_none_flat.jpg")
    metadata = tmp_path / "capture_metadata.csv"
    metadata.write_text("filename,device,condition,lighting,distance\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no row in capture metadata"):
        ingest(captures, tmp_path / "manifest.csv", metadata)


def test_midv_adapter_groups_photo_and_scan_as_genuine(tmp_path: Path) -> None:
    root = tmp_path / "midv"
    _image(root / "photos" / "passport" / "ID_001_front.jpg")
    _image(root / "scans" / "passport" / "ID_001_front.png")

    records = MIDV2020Adapter().build(root)

    assert len(records) == 2
    assert {record.label for record in records} == {"genuine"}
    assert {record.attack_type for record in records} == {"none"}
    assert {record.doc_type for record in records} == {"passport"}
    assert len({record.group_id for record in records}) == 1
    assert {record.source for record in records} == {"real"}


def test_idnet_adapter_parses_patterns_groups_and_subsamples(tmp_path: Path) -> None:
    location = tmp_path / "location_north"
    records_path = location / "metadata.csv"
    rows = [
        ("images/template_a.png", "genuine", "template-a", ""),
        ("images/template_a_copy.png", "genuine", "template-a", ""),
        ("images/fake_a.png", "forged", "template-a", "Text Replacement"),
        ("images/fake_b.png", "forged", "template-a", "Text Replacement"),
        ("images/fake_c.png", "forged", "template-a", "Copy-Move"),
    ]
    for filename, _, _, _ in rows:
        _image(location / filename)
    with records_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("filename", "label", "source_document", "fraud_pattern", "doc_type"))
        for filename, label, document_id, pattern in rows:
            writer.writerow((filename, label, document_id, pattern, "PAN"))

    records = IDNetAdapter(max_images_per_class=1, seed=9).build(location)

    assert len(records) == 3
    assert Counter((record.label, record.attack_type) for record in records) == Counter(
        {("genuine", "none"): 1, ("forged", "text_replace"): 1, ("forged", "copy_move"): 1}
    )
    assert {record.group_id for record in records} == {"idnet-template-a"}
    assert {record.location for record in records} == {"location_north"}
    assert {record.doc_type for record in records} == {"pan"}
    assert {record.seed for record in records} == {"9"}


def test_idnet_adapter_rejects_unmapped_fraud_pattern(tmp_path: Path) -> None:
    location = tmp_path / "location_unknown"
    _image(location / "fake.png")
    (location / "metadata.csv").write_text(
        "filename,label,source_document,fraud_pattern\nfake.png,forged,template-1,unknown-method\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unmapped IDNet fraud pattern"):
        IDNetAdapter().build(location)


def test_idnet_distinguishes_classical_and_generative_inpainting(tmp_path: Path) -> None:
    location = tmp_path / "location_inpainting"
    records_path = location / "metadata.csv"
    rows = [
        ("classical.png", "forged", "source-classical", "OpenCV inpainting"),
        ("generative.png", "forged", "source-generative", "Generative inpainting"),
    ]
    for filename, _, _, _ in rows:
        _image(location / filename)
    with records_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("filename", "label", "source_document", "fraud_pattern"))
        writer.writerows(rows)

    records = IDNetAdapter().build(location)

    assert {record.attack_type for record in records} == {"inpaint_classical", "ai_edit"}


def test_idnet_adapter_accepts_multiple_locations(tmp_path: Path) -> None:
    locations = [tmp_path / "location_a", tmp_path / "location_b"]
    for index, location in enumerate(locations):
        _image(location / f"doc_{index}.png")
        (location / "metadata.csv").write_text(
            "filename,label,source_document,fraud_pattern\n"
            f"doc_{index}.png,genuine,template-{index},\n",
            encoding="utf-8",
        )

    records = IDNetAdapter().build(locations)

    assert {record.location for record in records} == {"location_a", "location_b"}


def test_location_and_random_splits_keep_groups_atomic(tmp_path: Path) -> None:
    records = [
        ManifestRecord("a.png", "pan", "genuine", "none", "real", group_id="doc-a", location="a"),
        ManifestRecord("b.png", "pan", "forged", "splice", "real", group_id="doc-a", location="a"),
        ManifestRecord(
            "c.png",
            "passport",
            "genuine",
            "none",
            "real",
            group_id="doc-b",
            location="b",
        ),
        ManifestRecord("d.png", "passport", "forged", "copy_move", "synthetic", group_id="doc-c"),
    ]
    location_split = tmp_path / "location.csv"
    attack_split = tmp_path / "attack.csv"
    random_split = tmp_path / "random.csv"

    leave_location_out(records, location_split, "a")
    leave_attack_out(records, attack_split, "splice")
    random_stratified(records, random_split, test_size=0.5, seed=5)

    location_records = read_manifest(location_split)
    assert {record.split for record in location_records if record.group_id == "doc-a"} == {"test"}
    assert_no_group_leakage(location_records)
    attack_records = read_manifest(attack_split)
    assert {record.split for record in attack_records if record.group_id == "doc-a"} == {"test"}
    assert_no_group_leakage(attack_records)
    random_records = read_manifest(random_split)
    assert_no_group_leakage(random_records)
    assert {record.split for record in random_records} == {"train", "test"}


def test_leakage_check_fails_for_a_shared_group() -> None:
    records = [
        ManifestRecord("a.png", "pan", "genuine", "none", "real", split="train", group_id="same"),
        ManifestRecord("b.png", "pan", "forged", "splice", "real", split="test", group_id="same"),
    ]

    with pytest.raises(ValueError, match="group leakage"):
        assert_no_group_leakage(records)


def test_split_cli_writes_all_available_protocols_and_checks_leakage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = [
        ManifestRecord(
            "s1.png", "pan", "genuine", "none", "synthetic", group_id="s1", location="syn-a"
        ),
        ManifestRecord(
            "s2.png",
            "passport",
            "forged",
            "splice",
            "synthetic",
            group_id="s2",
            location="syn-b",
        ),
        ManifestRecord(
            "r1.png", "pan", "genuine", "none", "real", group_id="r1", location="real-a"
        ),
        ManifestRecord(
            "r2.png",
            "passport",
            "forged",
            "copy_move",
            "real",
            group_id="r2",
            location="real-b",
        ),
    ]
    manifest = tmp_path / "manifest.csv"
    output_dir = tmp_path / "splits"
    write_manifest(records, manifest)
    monkeypatch.setattr(
        sys,
        "argv",
        ["make_splits.py", str(manifest), "--output-dir", str(output_dir)],
    )

    make_splits_main()

    outputs = list(output_dir.glob("*.csv"))
    assert len(outputs) >= 1
    for output in outputs:
        assert_no_group_leakage(read_manifest(output))
    assert (output_dir / "synthetic_train_real_test.csv").is_file()
    assert (output_dir / "leave_location_out_real-a.csv").is_file()


def test_build_manifest_cli_reads_local_midv_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "midv"
    _image(root / "images" / "doc_001.png")
    output = tmp_path / "midv_manifest.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_manifest.py",
            str(root),
            str(output),
            "--dataset",
            "midv2020",
        ],
    )

    build_manifest_main()

    record = read_manifest(output)[0]
    assert (record.source, record.label, record.attack_type) == ("real", "genuine", "none")
