from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from docscreen.data.manifest import ManifestRecord, write_manifest
from docscreen.experiments.synthetic_to_real import (
    ATTACKS,
    _classification,
    _evaluation_rows,
    _metric_row,
    _partition_real_groups,
    _patch_head_features,
    _sample_group_indices,
    _synthetic_examples,
    _write_not_yet_run_summary,
    apply_domain_augmentations,
    run_synthetic_to_real,
    select_validation_threshold,
)


def _record(group: str, label: str, *, attack: str = "none", condition: str = "") -> ManifestRecord:
    return ManifestRecord(
        path=f"{group}-{label}.npy",
        doc_type="pan",
        label=label,
        attack_type=attack,
        source="real",
        group_id=group,
        condition=condition,
    )


def test_threshold_uses_only_genuine_validation_scores() -> None:
    records = [_record(f"genuine-{index}", "genuine") for index in range(20)] + [
        _record("forged-validation", "forged", attack="splice")
    ]
    scores = [index / 100 for index in range(20)] + [0.99]

    threshold = select_validation_threshold(records, scores)

    assert threshold == pytest.approx(0.19)
    assert np.mean(np.asarray(scores[:20]) >= threshold) <= 0.05


def test_real_partition_keeps_all_images_from_a_card_together() -> None:
    records = []
    for index in range(8):
        records.extend(
            [
                _record(f"card-{index}", "genuine"),
                _record(f"card-{index}", "forged", attack="text_replace"),
            ]
        )

    training, testing = _partition_real_groups(records, seed=19, test_fraction=0.5)

    training_groups = {record.group_id for record in training}
    testing_groups = {record.group_id for record in testing}
    assert training_groups.isdisjoint(testing_groups)
    assert len(training) == len(training_groups) * 2
    assert len(testing) == len(testing_groups) * 2
    assert {record.label for record in testing} == {"genuine", "forged"}


def test_group_bootstrap_keeps_card_images_as_one_sampling_unit() -> None:
    records = [
        _record("card-a", "genuine"),
        _record("card-a", "forged", attack="splice"),
        _record("card-b", "genuine"),
        _record("card-b", "forged", attack="inpaint_classical"),
    ]

    indexes = _sample_group_indices(records, np.random.default_rng(7))

    assert np.count_nonzero(indexes == 0) == np.count_nonzero(indexes == 1)
    assert np.count_nonzero(indexes == 2) == np.count_nonzero(indexes == 3)


def test_domain_augmentations_are_seeded_and_keep_masks_aligned() -> None:
    image = np.empty((120, 160, 3), dtype=np.uint8)
    image[:] = (40, 110, 200)
    mask = np.zeros((120, 160), dtype=np.uint8)
    mask[30:70, 40:80] = 1

    first_image, first_mask = apply_domain_augmentations(
        image, mask, {"print_scan", "moire", "perspective", "jpeg_chain", "lighting"}, seed=23
    )
    second_image, second_mask = apply_domain_augmentations(
        image, mask, {"print_scan", "moire", "perspective", "jpeg_chain", "lighting"}, seed=23
    )

    assert first_image.shape == image.shape
    assert first_mask.shape == mask.shape
    assert first_image.dtype == np.uint8
    assert np.array_equal(first_image, second_image)
    assert np.array_equal(first_mask, second_mask)
    assert not np.array_equal(first_image, image)
    assert np.all(np.diff(first_image.mean(axis=(0, 1))) > 0)


def test_synthetic_examples_cover_each_attack_and_keep_card_groups() -> None:
    examples = _synthetic_examples([31], set())

    assert len(examples) == 1 + len(ATTACKS)
    assert {example.record.group_id for example in examples} == {"synthetic-31"}
    assert {example.record.label for example in examples} == {"genuine", "forged"}
    assert sum(example.record.label == "genuine" for example in examples) == 1


def test_empty_idnet_patch_feature_batch_has_expected_head_shape() -> None:
    assert _patch_head_features(None, []).shape == (0, 8)


def test_genuine_only_metrics_leave_auc_and_tpr_not_estimable() -> None:
    records = [_record(f"midv-{index}", "genuine") for index in range(4)]

    row = _metric_row(
        "patch-lightgbm",
        "midv2020_photos_scans",
        records,
        [0.1, 0.2, 0.3, 0.4],
        0.25,
        seed=3,
        bootstrap_samples=30,
    )

    assert np.isnan(row["auroc"])
    assert np.isnan(row["tpr_at_5pct_fpr"])
    assert row["fpr_at_operating_threshold"] == pytest.approx(0.5)
    assert row["n_cards"] == 4
    assert row["fpr_at_operating_threshold_ci_low"] <= row["fpr_at_operating_threshold"]
    assert row["fpr_at_operating_threshold_ci_high"] >= row["fpr_at_operating_threshold"]


def test_genuine_only_dataset_has_no_attack_breakdowns() -> None:
    records = [_record(f"midv-{index}", "genuine", condition="photo") for index in range(3)]

    rows = _evaluation_rows(
        "patch-lightgbm",
        "midv2020_photos_scans",
        records,
        [0.1, 0.2, 0.3],
        0.25,
        seed=7,
        bootstrap_samples=12,
    )

    assert not any(row["breakdown"] == "attack" for row in rows)
    assert any(row["breakdown"] == "capture_condition" for row in rows)


def test_gap_classification_uses_the_predeclared_ci_rule() -> None:
    assert _classification(-0.04, 0.03) == "small"
    assert _classification(0.12, 0.24) == "large"
    assert _classification(-0.08, 0.13) == "inconclusive"
    assert _classification(float("nan"), float("nan")) == "inconclusive"


def test_missing_local_inputs_write_not_yet_run_without_metrics(tmp_path: Path) -> None:
    _write_not_yet_run_summary(tmp_path, ["capture manifest missing"])

    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "not yet run" in summary
    assert "gap classification: not yet run" in summary
    assert "capture manifest missing" in summary
    assert not list(tmp_path.glob("*.csv"))


@pytest.mark.skipif(
    importlib.util.find_spec("lightgbm") is None or importlib.util.find_spec("sklearn") is None,
    reason="RQ2 model dependencies are optional",
)
def test_tiny_local_run_writes_grouped_result_artifacts(tmp_path: Path) -> None:
    capture_records = []
    for card_index in range(8):
        for label in ("genuine", "forged"):
            image = np.full((96, 144, 3), 110, dtype=np.uint8)
            attack = "none"
            if label == "forged":
                image[24:48, 36:68] = 230
                attack = "splice"
            image_path = tmp_path / f"capture_{card_index}_{label}.npy"
            np.save(image_path, image)
            capture_records.append(
                ManifestRecord(
                    str(image_path),
                    "pan",
                    label,
                    attack,
                    "real",
                    group_id=f"physical-card-{card_index}",
                    condition="indoor",
                    location="phone",
                )
            )
    capture_manifest = tmp_path / "capture_manifest.csv"
    write_manifest(capture_records, capture_manifest)

    midv_root = tmp_path / "midv"
    midv_root.mkdir()
    midv_image = np.full((96, 144, 3), 125, dtype=np.uint8)
    Image.fromarray(midv_image).save(midv_root / "doc1.png")

    output = run_synthetic_to_real(
        capture_manifest,
        midv_root,
        output_dir=tmp_path / "results",
        confirm_mock_captures=True,
        accept_midv_license=True,
        seed=13,
        train_cards=2,
        validation_cards=2,
        test_cards=2,
        bootstrap_samples=8,
        fewshot_k_values=(0, 1),
        fewshot_repeats=1,
        lightgbm_rounds=4,
        include_cnn=False,
    )

    expected = {
        "synthetic_real_domain_metrics.csv",
        "synthetic_real_domain_fewshot.csv",
        "synthetic_real_domain_augmentation_ablation.csv",
        "synthetic_real_domain_models.csv",
    }
    assert expected.issubset({path.name for path in output.glob("*.csv")})
    assert (output / "synthetic_real_domain_fewshot_gap.svg").is_file()
    assert "Status: completed" in (output / "summary.md").read_text(encoding="utf-8")
    with (output / "synthetic_real_domain_metrics.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))
    midv_row = next(
        row
        for row in rows
        if row["evaluation_set"] == "midv2020_photos_scans" and row["breakdown"] == "overall"
    )
    assert midv_row["auroc"] == "nan"
    assert midv_row["tpr_at_5pct_fpr"] == "nan"
    assert midv_row["n_cards"] == "1"
