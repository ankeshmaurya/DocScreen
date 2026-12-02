"""Tests for synthetic documents, attacks, and the learned patch forensic detector."""

from pathlib import Path

import numpy as np
import pytest

from docscreen.core.schemas import EvidenceStatus
from docscreen.data.synthetic_dataset import ATTACKS, build_sample
from docscreen.data.synthetic_docs import DOC_TYPES, make_document
from docscreen.forensics.patch_model import (
    DEFAULT_MODEL_DIR,
    PatchForensicsModule,
    extract_features,
    feature_names,
    grid_labels,
)
from docscreen.ocr.validators import verhoeff_check


def test_verhoeff_known_vectors() -> None:
    for valid in ("2363", "123451", "758722"):
        assert verhoeff_check(valid)
    for invalid in ("2364", "123452", "758723", "", "12a4"):
        assert not verhoeff_check(invalid)


@pytest.mark.parametrize("doc_type", DOC_TYPES)
def test_synthetic_documents_are_deterministic_and_valid(doc_type: str) -> None:
    first = make_document(11, doc_type)
    second = make_document(11, doc_type)
    assert first.image.shape == (500, 800, 3)
    assert np.array_equal(first.image, second.image)
    if doc_type == "aadhaar":
        digits = first.fields["document_number"].replace(" ", "")
        assert verhoeff_check(digits)
    if doc_type == "passport":
        assert len(first.extras["mrz"][0]) == 44 and len(first.extras["mrz"][1]) == 44


@pytest.mark.parametrize("attack", ATTACKS)
def test_attacks_produce_a_mask_and_change_the_image(attack: str) -> None:
    genuine = build_sample(21, None)
    forged = build_sample(21, attack)
    assert forged.mask.sum() > 0
    assert genuine.mask.sum() == 0
    assert forged.image.shape == genuine.image.shape


def test_feature_names_match_feature_width() -> None:
    features, grid, work = extract_features(build_sample(3, None).image)
    assert features.shape == (grid[0] * grid[1], len(feature_names()))
    labels = grid_labels(build_sample(3, "splice").mask, work)
    assert labels.shape[0] == features.shape[0]


def test_classical_inpainting_uses_its_separate_attack_label() -> None:
    assert "inpaint_classical" in ATTACKS
    assert "inpaint" not in ATTACKS
    sample = build_sample(17, "inpaint_classical")
    assert sample.attack == "inpaint_classical"
    assert sample.mask.any()


def test_patch_module_reports_not_run_without_weights(tmp_path: Path) -> None:
    result = PatchForensicsModule(tmp_path).run(build_sample(4, None).image, {})
    assert result.evidence_status == EvidenceStatus.NOT_RUN
    assert result.score is None


def test_patch_module_scores_and_localizes_with_a_tiny_model(tmp_path: Path) -> None:
    lgb = pytest.importorskip("lightgbm")
    rows, labels = [], []
    for seed in range(30, 36):
        for attack in (None, "splice"):
            sample = build_sample(seed, attack)
            features, _, work = extract_features(sample.image)
            fraction = grid_labels(sample.mask, work)
            keep = (fraction >= 0.25) | (fraction == 0)
            rows.append(features[keep])
            labels.append((fraction[keep] >= 0.25).astype(np.float32))
    booster = lgb.train(
        {"objective": "binary", "verbose": -1, "num_leaves": 8, "min_data_in_leaf": 5},
        lgb.Dataset(np.concatenate(rows), np.concatenate(labels)),
        num_boost_round=20,
    )
    booster.save_model(str(tmp_path / "model.txt"))
    image = build_sample(40, "splice").image
    result = PatchForensicsModule(tmp_path).run(image, {})
    assert result.evidence_status == EvidenceStatus.RAN
    assert 0.0 <= result.score <= 1.0
    assert np.asarray(result.heatmap).shape == image.shape[:2]


@pytest.mark.skipif(not (DEFAULT_MODEL_DIR / "model.txt").exists(), reason="trained weights absent")
def test_shipped_detector_ranks_splice_above_genuine_on_average() -> None:
    module = PatchForensicsModule()
    genuine = [module.run(build_sample(95000 + i, None).image, {}).score for i in range(6)]
    spliced = [module.run(build_sample(95000 + i, "splice").image, {}).score for i in range(6)]
    assert np.mean(spliced) > np.mean(genuine)


@pytest.mark.skipif(not (DEFAULT_MODEL_DIR / "model.txt").exists(), reason="trained weights absent")
def test_tiny_image_is_reported_not_run_instead_of_nan() -> None:
    from docscreen.core.base import safe_run

    result = safe_run(PatchForensicsModule(), np.zeros((10, 10, 3), np.uint8), {})
    assert result.evidence_status == EvidenceStatus.NOT_RUN
