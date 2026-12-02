import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from docscreen.core.schemas import ModuleResult
from docscreen.data.manifest import ManifestRecord
from docscreen.experiments.fusion_vs_single import (
    _mcnemar_exact,
    _operating_threshold,
    _paired_auc_delta,
    _validate_patch_provenance,
    build_partitions,
    run_experiment,
)
from scripts.cache_module_outputs import cache_results


def _records(root: Path) -> list[ManifestRecord]:
    records = []
    document_types = ("aadhaar", "pan", "passport", "driving_licence")
    attacks = ("text_replace", "photo_replace", "splice")
    for index in range(12):
        group = f"synthetic-{index}"
        doc_type = document_types[index % len(document_types)]
        attack = attacks[index % len(attacks)]
        for label, attack_type in (("genuine", "none"), ("forged", attack)):
            records.append(
                ManifestRecord(
                    str(root / f"{group}-{label}.png"),
                    doc_type,
                    label,
                    attack_type,
                    "synthetic",
                    group_id=group,
                    seed=str(index + 300000),
                )
            )
    for index in range(2):
        group = f"real-{index}"
        for label, attack_type in (("genuine", "none"), ("forged", "splice")):
            records.append(
                ManifestRecord(
                    str(root / f"{group}-{label}.png"),
                    "pan",
                    label,
                    attack_type,
                    "real",
                    group_id=group,
                    condition="indoor",
                    seed=str(index + 400000),
                )
            )
    return records


def _cache_rows(records: list[ManifestRecord]) -> list[list[ModuleResult]]:
    rows = []
    for record in records:
        score = 0.1 if record.label == "genuine" else 0.9
        rows.append(
            [
                ModuleResult(
                    "quality",
                    score,
                    0.9,
                    details={"quality_result": {"blur": score}},
                ),
                ModuleResult(
                    "patch_forensics",
                    score,
                    0.9,
                    details={
                        "training_group_ids": ["independent-patch-card"],
                        "training_seeds": [900000],
                    },
                ),
                ModuleResult("ocr", score, 0.9),
                ModuleResult("classical_forensics", score, 0.9),
                ModuleResult("layout", score, 0.9),
                ModuleResult("codes", score, 0.9),
                ModuleResult("face", None, 0.0, available=False),
                ModuleResult("metadata", score, 0.9),
                ModuleResult("presentation", score, 0.9),
            ]
        )
    return rows


def test_partitions_keep_cards_together_and_real_groups_in_test(tmp_path: Path) -> None:
    records = _records(tmp_path)
    partitions = build_partitions(records, seed=3)

    assert any(partition.name == "random" for partition in partitions)
    assert any(partition.name.startswith("leave_one_attack_out:") for partition in partitions)
    assert any(
        partition.name.startswith("leave_one_document_type_out:") for partition in partitions
    )
    for partition in partitions:
        train = {records[index].group_id for index in partition.train}
        validation = {records[index].group_id for index in partition.validation}
        test = {records[index].group_id for index in partition.test}
        assert not train & validation
        assert not train & test
        assert not validation & test
        assert {"real-0", "real-1"} <= test


def test_threshold_paired_bootstrap_and_mcnemar_are_card_level() -> None:
    targets = np.asarray([0, 1, 0, 1])
    groups = ["card-a", "card-a", "card-b", "card-b"]
    first = np.asarray([0.1, 0.9, 0.2, 0.8])
    second = np.asarray([0.8, 0.2, 0.2, 0.8])

    threshold = _operating_threshold(np.asarray([0.1, 0.2, 0.9, 0.8]), targets)
    difference, low, high, cards = _paired_auc_delta(targets, first, second, groups, 30, 2)

    assert threshold > 0.2
    assert difference == 0.5
    assert low is not None and high is not None
    assert cards == 2
    assert _mcnemar_exact(targets, targets.astype(bool), targets.astype(bool)) == (1.0, 0, 0)


def test_patch_outputs_without_training_provenance_are_excluded(tmp_path: Path) -> None:
    records = _records(tmp_path)
    rows = _cache_rows(records)
    rows[0][1] = ModuleResult("patch_forensics", 0.7, 0.8)

    safe_rows, status = _validate_patch_provenance(rows, records)

    assert "excluded" in status
    assert safe_rows[0][1].available is False


def test_experiment_writes_common_split_results_and_truthful_summary(tmp_path: Path) -> None:
    records = _records(tmp_path)
    manifest = tmp_path / "manifest.csv"
    from docscreen.data.manifest import write_manifest

    write_manifest(records, manifest)
    cache = tmp_path / "cache.json"
    cache_results(
        _cache_rows(records),
        [int(record.label == "forged") for record in records],
        cache,
        records,
    )
    output = run_experiment(
        manifest,
        cache,
        tmp_path / "results",
        seed=11,
        bootstrap_samples=20,
        cnn_epochs=1,
        confirm_mock_captures=True,
    )

    assert (output / "metrics.csv").is_file()
    assert (output / "comparisons.csv").is_file()
    assert (output / "ablations.csv").is_file()
    assert (output / "shap_lightgbm.csv").is_file()
    assert (output / "summary.md").is_file()
    with (output / "metrics.csv").open(newline="", encoding="utf-8") as handle:
        metric_rows = list(csv.DictReader(handle))
    assert metric_rows
    assert {row["system"] for row in metric_rows} >= {
        "patch_forensics",
        "ocr",
        "classical_forensics",
        "fusion_weighted_average",
    }
    summary = (output / "summary.md").read_text(encoding="utf-8")
    assert "95% CI" in summary
    assert "not reliably beat" in summary or "beats the best single" in summary
    assert "Pretrained-model fusion additions" in summary
    assert "trufor" in summary
    with (output / "ablations.csv").open(newline="", encoding="utf-8") as handle:
        addition_rows = [
            row for row in csv.DictReader(handle) if row.get("added_module") == "trufor"
        ]
    assert addition_rows
    assert addition_rows[0]["status"] == "not run"
    assert addition_rows[0]["reason"]
    with (output / "model_provenance.csv").open(newline="", encoding="utf-8") as handle:
        provenance_rows = list(csv.DictReader(handle))
    assert {row["model"] for row in provenance_rows} >= {
        "PaddleOCR",
        "TruFor",
        "NGIML",
        "InsightFace buffalo_l",
        "PP-DocLayoutV3",
    }
    assert (output / "manifests" / "random_train.csv").is_file()
    assert (output / "manifests" / "random_validation.csv").is_file()
    assert (output / "manifests" / "random_test.csv").is_file()


def test_missing_inputs_report_not_yet_run_without_metrics(tmp_path: Path) -> None:
    output = run_experiment(
        tmp_path / "missing.csv",
        tmp_path / "missing-cache.json",
        tmp_path / "results",
    )
    assert "not yet run" in (output / "summary.md").read_text(encoding="utf-8")
    assert not (output / "metrics.csv").exists()
    assert (output / "model_provenance.csv").is_file()


def test_real_capture_confirmation_and_midv_licence_are_required(tmp_path: Path) -> None:
    records = _records(tmp_path)
    records[-1] = replace(records[-1], location="midv2020")
    manifest = tmp_path / "manifest.csv"
    from docscreen.data.manifest import write_manifest

    write_manifest(records, manifest)
    cache = tmp_path / "cache.json"
    cache_results(
        _cache_rows(records),
        [int(record.label == "forged") for record in records],
        cache,
        records,
    )

    output = run_experiment(
        manifest,
        cache,
        tmp_path / "results",
        confirm_mock_captures=True,
    )

    summary = (output / "summary.md").read_text(encoding="utf-8")
    assert "MIDV-2020" in summary
    assert "accept-midv-license" in summary
