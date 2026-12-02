"""Run leakage-safe RQ1 comparisons from one manifest and one module cache."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import random
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from docscreen.core.schemas import EvidenceStatus, ModuleResult
from docscreen.data.manifest import ManifestRecord, read_manifest, write_manifest
from docscreen.data.splits import assert_no_group_leakage
from docscreen.fusion.calibration import ProbabilityCalibrator
from docscreen.fusion.features import feature_matrix
from docscreen.fusion.models import (
    LightGBMFusion,
    create_fusion_model,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "data" / "manifest.csv"
DEFAULT_CACHE = ROOT / "results" / "fusion_vs_single" / "module_outputs.json"
DEFAULT_OUTPUT = ROOT / "results" / "fusion_vs_single"
BASE_MODULES = (
    "quality",
    "patch_forensics",
    "ocr",
    "classical_forensics",
    "layout",
    "codes",
    "face",
    "metadata",
    "presentation",
)
PRETRAINED_MODULES = (
    "paddleocr",
    "trufor",
    "ngiml",
    "insightface",
    "ppdoclayout",
)
MODULES = BASE_MODULES + PRETRAINED_MODULES
SINGLE_SYSTEMS = {
    "patch_forensics": "patch_forensics",
    "ocr": "ocr",
    "classical_forensics": "classical_forensics",
}
FUSION_STRATEGIES = ("weighted_average", "logistic_regression", "lightgbm")
TARGET_FPR = 0.05


@dataclass(frozen=True)
class Partition:
    """One exact, group-disjoint train/validation/test assignment."""

    name: str
    train: tuple[int, ...]
    validation: tuple[int, ...]
    test: tuple[int, ...]
    held_out: str = ""


@dataclass
class FittedCandidate:
    """Model, validation calibration, and aligned split predictions."""

    system: str
    strategy: str
    model: Any
    calibrator: ProbabilityCalibrator
    threshold: float
    validation_auc: float
    validation_scores: np.ndarray
    test_scores: np.ndarray
    module_names: tuple[str, ...] = MODULES


def run_experiment(
    manifest_path: str | Path = DEFAULT_MANIFEST,
    cache_path: str | Path = DEFAULT_CACHE,
    output_dir: str | Path = DEFAULT_OUTPUT,
    *,
    seed: int = 42,
    bootstrap_samples: int = 1000,
    validation_fraction: float = 0.2,
    test_fraction: float = 0.2,
    cnn_epochs: int = 5,
    cnn_batch_size: int = 8,
    cnn_image_size: int = 128,
    cnn_device: str = "cpu",
    skip_cnn: bool = False,
    resnet50_weights: str | Path | None = None,
    mobilenet_v2_weights: str | Path | None = None,
    confirm_mock_captures: bool = False,
    accept_midv_license: bool = False,
) -> Path:
    """Run RQ1 using only local inputs and group-disjoint partitions."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if not 0 < validation_fraction < 1 or not 0 < test_fraction < 1:
        raise ValueError("validation_fraction and test_fraction must be between zero and one")
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    missing = [
        str(path)
        for path in (Path(manifest_path), Path(cache_path))
        if not path.is_file()
    ]
    if missing:
        _write_not_run(output, "Missing local inputs: " + ", ".join(missing), seed)
        return output

    records = _normalize_records(read_manifest(manifest_path))
    if not records:
        _write_not_run(output, f"Manifest contains no records: {manifest_path}", seed)
        return output
    try:
        _validate_records(records)
    except ValueError as error:
        _write_not_run(output, f"Invalid or leaking manifest: {error}", seed)
        raise
    if not any(record.source == "real" for record in records):
        _write_not_run(
            output,
            "The manifest has no real-capture rows. Add contributor-printed mock-card "
            "captures and regenerate the module cache before running RQ1.",
            seed,
        )
        return output
    if not confirm_mock_captures:
        _write_not_run(
            output,
            "Pass --confirm-mock-captures only after verifying that all contributor "
            "capture rows contain printed mock cards.",
            seed,
        )
        return output
    has_midv = any(
        record.location.casefold().replace("_", "-") in {"midv2020", "midv-2020"}
        for record in records
    )
    if has_midv and not accept_midv_license:
        _write_not_run(
            output,
            "MIDV-2020 rows are present; review and accept the release licence, then pass "
            "--accept-midv-license.",
            seed,
        )
        return output
    try:
        module_rows = _load_cache(cache_path, records)
    except ValueError as error:
        _write_not_run(output, f"Invalid module cache: {error}", seed)
        raise
    _write_model_provenance(
        output,
        module_rows,
        seed,
        resnet50_weights,
        mobilenet_v2_weights,
        skip_cnn=skip_cnn,
    )

    metrics_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    ablation_rows: list[dict[str, Any]] = []
    shap_rows: list[dict[str, Any]] = []
    protocol_rows: list[dict[str, Any]] = []
    manifest_dir = output / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    for partition in build_partitions(
        records,
        seed=seed,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
    ):
        try:
            _write_partition_manifests(records, partition, manifest_dir)
            protocol_metrics, comparison, ablations, shap, statuses = _run_partition(
                records,
                module_rows,
                partition,
                seed=seed,
                bootstrap_samples=bootstrap_samples,
                cnn_epochs=cnn_epochs,
                cnn_batch_size=cnn_batch_size,
                cnn_image_size=cnn_image_size,
                cnn_device=cnn_device,
                skip_cnn=skip_cnn,
                resnet50_weights=resnet50_weights,
                mobilenet_v2_weights=mobilenet_v2_weights,
                manifest_dir=manifest_dir,
            )
        except (ValueError, RuntimeError, ImportError) as error:
            protocol_rows.append(
                {
                    "protocol": partition.name,
                    "held_out": partition.held_out,
                    "status": "not run",
                    "reason": f"{type(error).__name__}: {error}",
                    "seed": seed,
                }
            )
            continue
        metrics_rows.extend(protocol_metrics)
        if comparison is not None:
            comparison_rows.append(comparison)
        ablation_rows.extend(ablations)
        shap_rows.extend(shap)
        protocol_rows.append(
            {
                "protocol": partition.name,
                "held_out": partition.held_out,
                "status": "completed",
                "reason": "",
                "train_images": len(partition.train),
                "validation_images": len(partition.validation),
                "test_images": len(partition.test),
                "train_cards": len({records[index].group_id for index in partition.train}),
                "validation_cards": len(
                    {records[index].group_id for index in partition.validation}
                ),
                "test_cards": len({records[index].group_id for index in partition.test}),
                "seed": seed,
                **statuses,
            }
        )

    _write_csv(output / "metrics.csv", metrics_rows)
    _write_csv(output / "comparisons.csv", comparison_rows)
    _write_csv(output / "ablations.csv", ablation_rows)
    _write_csv(output / "shap_lightgbm.csv", shap_rows)
    _write_csv(output / "protocols.csv", protocol_rows)
    _write_summary(output, comparison_rows, protocol_rows)
    return output


def build_partitions(
    records: Sequence[ManifestRecord],
    *,
    seed: int = 42,
    validation_fraction: float = 0.2,
    test_fraction: float = 0.2,
) -> list[Partition]:
    """Create common random, hard, and synthetic-train/real-test partitions."""
    _validate_records(records)
    group_indices: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        group_indices[record.group_id].append(index)
    real_groups = {
        group for group, indices in group_indices.items()
        if any(records[index].source == "real" for index in indices)
    }
    synthetic_groups = set(group_indices) - real_groups
    partitions: list[Partition] = []

    random_test, random_train_val = _three_way_group_split(
        records,
        synthetic_groups,
        test_fraction,
        validation_fraction,
        seed,
    )
    random_train, random_validation = random_train_val
    partitions.append(
        _partition_from_groups(
            "random",
            records,
            group_indices,
            random_train,
            random_validation,
            random_test | real_groups,
        )
    )

    attacks = sorted(
        {
            record.attack_type
            for record in records
            if record.source == "synthetic"
            and record.label == "forged"
            and record.attack_type != "none"
        }
    )
    for attack in attacks:
        held = {
            group
            for group in synthetic_groups
            if any(
                records[index].attack_type == attack and records[index].label == "forged"
                for index in group_indices[group]
            )
        }
        train, validation = _train_validation_groups(
            records, synthetic_groups - held, validation_fraction, seed + len(partitions)
        )
        partitions.append(
            _partition_from_groups(
                f"leave_one_attack_out:{attack}",
                records,
                group_indices,
                train,
                validation,
                held | real_groups,
                attack,
            )
        )

    doc_types = sorted(
        {
            record.doc_type
            for record in records
            if record.source == "synthetic" and record.doc_type != "other"
        }
    )
    for doc_type in doc_types:
        held = {
            group
            for group in synthetic_groups
            if any(records[index].doc_type == doc_type for index in group_indices[group])
        }
        train, validation = _train_validation_groups(
            records, synthetic_groups - held, validation_fraction, seed + len(partitions)
        )
        partitions.append(
            _partition_from_groups(
                f"leave_one_document_type_out:{doc_type}",
                records,
                group_indices,
                train,
                validation,
                held | real_groups,
                doc_type,
            )
        )

    train, validation = _train_validation_groups(
        records, synthetic_groups, validation_fraction, seed + len(partitions)
    )
    partitions.append(
        _partition_from_groups(
            "synthetic_train_real_test",
            records,
            group_indices,
            train,
            validation,
            real_groups,
        )
    )
    return partitions


def _three_way_group_split(
    records: Sequence[ManifestRecord],
    groups: set[str],
    test_fraction: float,
    validation_fraction: float,
    seed: int,
) -> tuple[set[str], tuple[set[str], set[str]]]:
    rng = random.Random(seed)
    train: set[str] = set()
    validation: set[str] = set()
    test: set[str] = set()
    for stratum in _strata(records, groups).values():
        rng.shuffle(stratum)
        if len(stratum) < 3:
            train.update(stratum)
            continue
        test_count = min(len(stratum) - 2, max(1, round(len(stratum) * test_fraction)))
        test.update(stratum[:test_count])
        remaining = stratum[test_count:]
        validation_count = min(
            len(remaining) - 1,
            max(1, round(len(remaining) * validation_fraction)),
        )
        validation.update(remaining[:validation_count])
        train.update(remaining[validation_count:])
    if not test and len(train) >= 3:
        selected = sorted(train)[0]
        train.remove(selected)
        test.add(selected)
    if not validation and len(train) >= 2:
        selected = sorted(train)[-1]
        train.remove(selected)
        validation.add(selected)
    return test, (train, validation)


def _train_validation_groups(
    records: Sequence[ManifestRecord],
    groups: set[str],
    validation_fraction: float,
    seed: int,
) -> tuple[set[str], set[str]]:
    rng = random.Random(seed)
    train: set[str] = set()
    validation: set[str] = set()
    for stratum in _strata(records, groups).values():
        rng.shuffle(stratum)
        if len(stratum) == 1:
            train.update(stratum)
            continue
        count = min(len(stratum) - 1, max(1, round(len(stratum) * validation_fraction)))
        validation.update(stratum[:count])
        train.update(stratum[count:])
    return train, validation


def _strata(
    records: Sequence[ManifestRecord], groups: set[str]
) -> dict[tuple[tuple[str, str], ...], list[str]]:
    labels: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for record in records:
        if record.group_id in groups:
            labels[record.group_id].add((record.doc_type, record.label))
    result: dict[tuple[tuple[str, str], ...], list[str]] = defaultdict(list)
    for group, signature in labels.items():
        result[tuple(sorted(signature))].append(group)
    return result


def _partition_from_groups(
    name: str,
    records: Sequence[ManifestRecord],
    group_indices: dict[str, list[int]],
    train_groups: set[str],
    validation_groups: set[str],
    test_groups: set[str],
    held_out: str = "",
) -> Partition:
    if (
        train_groups & validation_groups
        or train_groups & test_groups
        or validation_groups & test_groups
    ):
        raise ValueError(f"group leakage while constructing {name}")
    expected = set(group_indices)
    assigned = train_groups | validation_groups | test_groups
    if assigned != expected:
        missing = sorted(expected - assigned)
        extra = sorted(assigned - expected)
        raise ValueError(f"{name} leaves groups unassigned={missing} or unknown={extra}")
    train = tuple(sorted(index for group in train_groups for index in group_indices[group]))
    validation = tuple(
        sorted(index for group in validation_groups for index in group_indices[group])
    )
    test = tuple(sorted(index for group in test_groups for index in group_indices[group]))
    split_records = [
        replace(
            record,
            split=(
                "train"
                if record.group_id in train_groups
                else "validation"
                if record.group_id in validation_groups
                else "test"
            ),
        )
        for record in records
    ]
    assert_no_group_leakage(split_records)
    return Partition(name, train, validation, test, held_out)


def _write_partition_manifests(
    records: Sequence[ManifestRecord], partition: Partition, directory: Path
) -> None:
    slug = partition.name.replace(":", "_")
    for split_name, indices in (
        ("train", partition.train),
        ("validation", partition.validation),
        ("test", partition.test),
    ):
        path = directory / f"{slug}_{split_name}.csv"
        write_manifest([replace(records[index], split=split_name) for index in indices], path)


def _run_partition(
    records: Sequence[ManifestRecord],
    module_rows: Sequence[Sequence[ModuleResult]],
    partition: Partition,
    *,
    seed: int,
    bootstrap_samples: int,
    cnn_epochs: int,
    cnn_batch_size: int,
    cnn_image_size: int,
    cnn_device: str,
    skip_cnn: bool,
    resnet50_weights: str | Path | None,
    mobilenet_v2_weights: str | Path | None,
    manifest_dir: Path,
) -> tuple[
    list[dict[str, Any]],
    dict[str, Any] | None,
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, str],
]:
    train_ids = np.asarray(partition.train, dtype=int)
    validation_ids = np.asarray(partition.validation, dtype=int)
    test_ids = np.asarray(partition.test, dtype=int)
    train_y = _labels(records, train_ids)
    validation_y = _labels(records, validation_ids)
    test_y = _labels(records, test_ids)
    if len(train_ids) == 0 or len(validation_ids) == 0 or len(test_ids) == 0:
        raise ValueError("train, validation, and test partitions must all be non-empty")
    if len(np.unique(train_y)) != 2 or len(np.unique(validation_y)) != 2:
        raise ValueError("training and validation partitions must each contain both labels")

    statuses: dict[str, str] = {}
    safe_module_rows, patch_status = _validate_patch_provenance(module_rows, records)
    statuses["patch_provenance"] = patch_status
    candidates: list[FittedCandidate] = []
    for system, module_name in SINGLE_SYSTEMS.items():
        result = _fit_single_module(
            system,
            module_name,
            safe_module_rows,
            train_ids,
            validation_ids,
            test_ids,
            validation_y,
            seed,
        )
        if result is None:
            statuses[system] = "not run: module output missing on at least one split row"
        else:
            candidates.append(result)
            statuses[system] = "available"

    for architecture, system, weights in (
        ("resnet50", "resnet50", resnet50_weights),
        ("mobilenet_v2", "mobilenet_v2", mobilenet_v2_weights),
    ):
        if skip_cnn:
            statuses[system] = "not run: CNN baselines explicitly skipped"
            continue
        result, status = _fit_cnn(
            architecture,
            records,
            partition,
            validation_y,
            manifest_dir,
            weights,
            seed=seed,
            epochs=cnn_epochs,
            batch_size=cnn_batch_size,
            image_size=cnn_image_size,
            device=cnn_device,
        )
        statuses[system] = status
        if result is not None:
            candidates.append(result)

    fusion_candidates, fusion_statuses = _fit_fusion_candidates(
        safe_module_rows,
        records,
        train_ids,
        validation_ids,
        test_ids,
        validation_y,
        MODULES,
        seed=seed,
    )
    candidates.extend(fusion_candidates)
    statuses.update(fusion_statuses)
    baseline_candidates, baseline_statuses = _fit_fusion_candidates(
        safe_module_rows,
        records,
        train_ids,
        validation_ids,
        test_ids,
        validation_y,
        BASE_MODULES,
        seed=seed,
    )
    statuses.update(
        {f"base_{name}": status for name, status in baseline_statuses.items()}
    )
    for candidate in baseline_candidates:
        candidate.system = f"fusion_base_{candidate.strategy}"
    candidates.extend(baseline_candidates)
    best_base = _best_candidate(baseline_candidates)

    pretrained_additions: dict[
        str, tuple[FittedCandidate | None, float | None, float | None, float | None, int]
    ] = {}
    for module_name in PRETRAINED_MODULES:
        available = any(
            result.name == module_name and result.available
            for index in np.concatenate((train_ids, validation_ids, test_ids))
            for result in safe_module_rows[int(index)]
        )
        if not available:
            reasons = [
                reason
                for index in np.concatenate((train_ids, validation_ids, test_ids))
                for result in safe_module_rows[int(index)]
                if result.name == module_name
                for reason in result.reasons
            ]
            pretrained_additions[module_name] = (
                None,
                None,
                None,
                None,
                0,
            )
            statuses[f"fusion_plus_{module_name}"] = (
                "; ".join(dict.fromkeys(reasons))
                or "verified pretrained outputs were not cached"
            )
            continue
        added_candidates, added_statuses = _fit_fusion_candidates(
            safe_module_rows,
            records,
            train_ids,
            validation_ids,
            test_ids,
            validation_y,
            BASE_MODULES + (module_name,),
            seed=seed,
        )
        statuses.update(
            {f"plus_{module_name}_{name}": status for name, status in added_statuses.items()}
        )
        for candidate in added_candidates:
            candidate.system = f"fusion_plus_{module_name}_{candidate.strategy}"
        candidates.extend(added_candidates)
        best_added = _best_candidate(added_candidates)
        if best_added is None or best_base is None:
            pretrained_additions[module_name] = (
                None,
                None,
                None,
                None,
                0,
            )
            continue
        delta, low, high, cards = _paired_auc_delta(
            test_y,
            best_added.test_scores,
            best_base.test_scores,
            [records[index].group_id for index in test_ids],
            bootstrap_samples,
            seed + len(pretrained_additions) + 77,
        )
        pretrained_additions[module_name] = (best_added, delta, low, high, cards)
    if not candidates:
        raise ValueError("no single-system or fusion candidate produced valid predictions")

    metric_rows: list[dict[str, Any]] = []
    for candidate in candidates:
        metric_rows.extend(
            _candidate_metrics(
                candidate,
                records,
                test_ids,
                test_y,
                partition,
                bootstrap_samples,
                seed,
            )
        )

    best_single = _best_candidate(
        [candidate for candidate in candidates if not candidate.system.startswith("fusion_")]
    )
    best_fusion = _best_candidate(
        [candidate for candidate in candidates if candidate.system.startswith("fusion_")]
    )
    comparison: dict[str, Any] | None = None
    if best_single is not None and best_fusion is not None:
        comparison = _compare_candidates(
            best_fusion,
            best_single,
            records,
            test_ids,
            test_y,
            partition,
            bootstrap_samples,
            seed,
        )

    selected_full = best_fusion
    ablation_rows: list[dict[str, Any]] = []
    for module_name, (candidate, delta, low, high, cards) in pretrained_additions.items():
        if candidate is None:
            ablation_rows.append(
                {
                    "protocol": partition.name,
                    "added_module": module_name,
                    "status": "not run",
                    "reason": statuses.get(
                        f"fusion_plus_{module_name}",
                        "no valid baseline or augmented fusion candidate",
                    ),
                }
            )
            continue
        ablation_rows.append(
            {
                "protocol": partition.name,
                "added_module": module_name,
                "status": "completed",
                "strategy": candidate.strategy,
                "base_fusion_auroc": _number(_auc(test_y, best_base.test_scores))
                if best_base is not None
                else None,
                "addition_auroc": _number(_auc(test_y, candidate.test_scores)),
                "delta_auroc_vs_base": _number(delta),
                "delta_ci_low": _number(low),
                "delta_ci_high": _number(high),
                "sample_size_images": len(test_ids),
                "sample_size_cards": cards,
                "reason": "",
            }
        )
    shap_rows: list[dict[str, Any]] = []
    if selected_full is not None:
        for module in MODULES:
            ablated_modules = tuple(name for name in MODULES if name != module)
            ablated, _ = _fit_fusion_candidates(
                safe_module_rows,
                records,
                train_ids,
                validation_ids,
                test_ids,
                validation_y,
                ablated_modules,
                seed=seed,
            )
            selected_ablation = _best_candidate(ablated)
            if selected_ablation is None:
                ablation_rows.append(
                    {
                        "protocol": partition.name,
                        "removed_module": module,
                        "status": "not run",
                        "reason": "no available fusion strategy",
                    }
                )
                continue
            baseline_auc = _auc(test_y, selected_full.test_scores)
            ablation_auc = _auc(test_y, selected_ablation.test_scores)
            delta, low, high, cards = _paired_auc_delta(
                test_y,
                selected_ablation.test_scores,
                selected_full.test_scores,
                [records[index].group_id for index in test_ids],
                bootstrap_samples,
                seed + len(ablation_rows) + 1,
            )
            ablation_rows.append(
                {
                    "protocol": partition.name,
                    "removed_module": module,
                    "strategy": selected_ablation.strategy,
                    "status": "completed",
                    "auroc": _number(ablation_auc),
                    "auroc_ci_low": _number(
                        _bootstrap_ci(
                            test_y,
                            selected_ablation.test_scores,
                            [records[index].group_id for index in test_ids],
                            _auc,
                            bootstrap_samples,
                            seed + len(ablation_rows) + 2,
                        )[0]
                    ),
                    "auroc_ci_high": _number(
                        _bootstrap_ci(
                            test_y,
                            selected_ablation.test_scores,
                            [records[index].group_id for index in test_ids],
                            _auc,
                            bootstrap_samples,
                            seed + len(ablation_rows) + 3,
                        )[1]
                    ),
                    "delta_auroc_vs_full": _number(delta),
                    "delta_ci_low": _number(low),
                    "delta_ci_high": _number(high),
                    "sample_size_images": len(test_ids),
                    "sample_size_cards": cards,
                    "seed": seed,
                    "full_fusion_auroc": _number(baseline_auc),
                    "reason": "",
                }
            )

        for candidate in fusion_candidates:
            if candidate.strategy != "lightgbm" or not isinstance(candidate.model, LightGBMFusion):
                continue
            if candidate.model.model is None:
                continue
            shap_rows.extend(
                _lightgbm_shap(
                    candidate,
                    safe_module_rows,
                    records,
                    test_ids,
                    partition,
                    bootstrap_samples,
                    seed,
                )
            )
    if not any(row.get("protocol") == partition.name for row in shap_rows):
        shap_rows.append(
            {
                "protocol": partition.name,
                "status": "not available",
                "reason": "A fitted LightGBM fusion model was unavailable.",
                "sample_size_images": len(test_ids),
                "sample_size_cards": len({records[index].group_id for index in test_ids}),
            }
        )
    return metric_rows, comparison, ablation_rows, shap_rows, statuses


def _fit_single_module(
    system: str,
    module_name: str,
    module_rows: Sequence[Sequence[ModuleResult]],
    train_ids: np.ndarray,
    validation_ids: np.ndarray,
    test_ids: np.ndarray,
    validation_y: np.ndarray,
    seed: int,
) -> FittedCandidate | None:
    result_map = [
        {result.name: result for result in module_rows[index]}
        for index in np.concatenate((train_ids, validation_ids, test_ids))
    ]
    scores: list[float] = []
    for row in result_map:
        result = row.get(module_name)
        if result is None or not result.available or result.score is None:
            return None
        scores.append(float(result.score))
    all_ids = np.concatenate((train_ids, validation_ids, test_ids))
    score_by_index = {int(index): score for index, score in zip(all_ids, scores, strict=True)}
    val_raw = np.asarray([score_by_index[int(index)] for index in validation_ids])
    test_raw = np.asarray([score_by_index[int(index)] for index in test_ids])
    calibrator = ProbabilityCalibrator("platt", random_state=seed).fit(val_raw, validation_y)
    val_score = np.clip(calibrator.predict(val_raw), 0.0, 1.0)
    threshold = _operating_threshold(val_score, validation_y)
    return FittedCandidate(
        system,
        module_name,
        None,
        calibrator,
        threshold,
        _auc(validation_y, val_score),
        val_score,
        np.clip(calibrator.predict(test_raw), 0.0, 1.0),
        (module_name,),
    )


def _fit_fusion_candidates(
    module_rows: Sequence[Sequence[ModuleResult]],
    records: Sequence[ManifestRecord],
    train_ids: np.ndarray,
    validation_ids: np.ndarray,
    test_ids: np.ndarray,
    validation_y: np.ndarray,
    module_names: tuple[str, ...],
    *,
    seed: int,
) -> tuple[list[FittedCandidate], dict[str, str]]:
    indices = np.concatenate((train_ids, validation_ids, test_ids))
    selected_rows = [module_rows[int(index)] for index in indices]
    doc_types = [records[int(index)].doc_type for index in indices]
    matrix, feature_names = feature_matrix(
        selected_rows,
        doc_types=doc_types,
        module_names=module_names,
    )
    train_end = len(train_ids)
    validation_end = train_end + len(validation_ids)
    train_x = matrix[:train_end]
    validation_x = matrix[train_end:validation_end]
    test_x = matrix[validation_end:]
    train_y = _labels(records, train_ids)
    candidates: list[FittedCandidate] = []
    statuses: dict[str, str] = {}
    for strategy in FUSION_STRATEGIES:
        system = f"fusion_{strategy}"
        if strategy == "lightgbm" and importlib.util.find_spec("lightgbm") is None:
            statuses[system] = "not run: LightGBM is not installed"
            continue
        model = create_fusion_model(
            strategy,
            **(
                {"module_names": module_names}
                if strategy == "weighted_average"
                else {"random_state": seed}
            ),
        )
        try:
            model.fit(train_x, train_y)
            if strategy == "lightgbm" and (
                not isinstance(model, LightGBMFusion) or model.model is None
            ):
                statuses[system] = "not run: LightGBM model unavailable (fallback rejected)"
                continue
            raw_validation = np.clip(model.predict_proba(validation_x), 0.0, 1.0)
            calibrator = ProbabilityCalibrator("platt", random_state=seed).fit(
                raw_validation, validation_y
            )
            validation_scores = np.clip(calibrator.predict(raw_validation), 0.0, 1.0)
            raw_test = np.clip(model.predict_proba(test_x), 0.0, 1.0)
            test_scores = np.clip(calibrator.predict(raw_test), 0.0, 1.0)
            candidates.append(
                FittedCandidate(
                    system,
                    strategy,
                    model,
                    calibrator,
                    _operating_threshold(validation_scores, validation_y),
                    _auc(validation_y, validation_scores),
                    validation_scores,
                    test_scores,
                    module_names,
                )
            )
            statuses[system] = "available"
        except (ImportError, RuntimeError, ValueError) as error:
            statuses[system] = f"not run: {type(error).__name__}: {error}"
    if not candidates and not statuses:
        statuses["fusion"] = f"not run: no feature columns: {feature_names}"
    return candidates, statuses


def _fit_cnn(
    architecture: str,
    records: Sequence[ManifestRecord],
    partition: Partition,
    validation_y: np.ndarray,
    manifest_dir: Path,
    weights: str | Path | None,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    image_size: int,
    device: str,
) -> tuple[FittedCandidate | None, str]:
    if importlib.util.find_spec("torch") is None:
        return None, "not run: PyTorch is unavailable; CPU-only path skips CNNs"
    if weights is None:
        return None, "not run: provide local pretrained weights; automatic downloads are disabled"
    if device.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            return None, "not run: requested CUDA device is unavailable"
    try:
        from docscreen.baselines.vision import MobileNetClassifier, ResNetClassifier

        slug = partition.name.replace(":", "_")
        train_manifest = manifest_dir / f"{slug}_train.csv"
        classifier_type = ResNetClassifier if architecture == "resnet50" else MobileNetClassifier
        classifier = classifier_type(
            image_size=image_size,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            device=device,
            pretrained_weights=weights,
        ).fit(train_manifest)
        validation_paths = [records[index].path for index in partition.validation]
        test_paths = [records[index].path for index in partition.test]
        validation_raw = classifier.predict_proba(validation_paths)
        test_raw = classifier.predict_proba(test_paths)
        calibrator = ProbabilityCalibrator("platt", random_state=seed).fit(
            validation_raw, validation_y
        )
        validation_scores = np.clip(calibrator.predict(validation_raw), 0.0, 1.0)
        return (
            FittedCandidate(
                architecture,
                "locally_pretrained_fine_tune",
                classifier,
                calibrator,
                _operating_threshold(validation_scores, validation_y),
                _auc(validation_y, validation_scores),
                validation_scores,
                np.clip(calibrator.predict(test_raw), 0.0, 1.0),
            ),
            "available",
        )
    except (ImportError, FileNotFoundError, RuntimeError, ValueError) as error:
        return None, f"not run: {type(error).__name__}: {error}"


def _candidate_metrics(
    candidate: FittedCandidate,
    records: Sequence[ManifestRecord],
    test_ids: np.ndarray,
    targets: np.ndarray,
    partition: Partition,
    bootstrap_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    groups = [records[index].group_id for index in test_ids]
    selections: list[tuple[str, str, np.ndarray]] = [
        ("overall", "all", np.ones(len(test_ids), bool))
    ]
    for attack in sorted(
        {
            records[index].attack_type
            for index in test_ids
            if records[index].label == "forged" and records[index].attack_type != "none"
        }
    ):
        keep = np.asarray(
            [
                records[index].label == "genuine"
                or records[index].attack_type == attack
                for index in test_ids
            ],
            dtype=bool,
        )
        selections.append(("attack", attack, keep))
    conditions = sorted(
        {
            records[index].condition or "unspecified"
            for index in test_ids
            if records[index].source == "real"
        }
    )
    for condition in conditions:
        keep = np.asarray(
            [
                records[index].source == "real"
                and (records[index].condition or "unspecified") == condition
                for index in test_ids
            ],
            dtype=bool,
        )
        selections.append(("capture_condition", condition, keep))
    rows: list[dict[str, Any]] = []
    for breakdown, value, selection in selections:
        selected_targets = targets[selection]
        selected_scores = candidate.test_scores[selection]
        selected_groups = [group for group, chosen in zip(groups, selection, strict=True) if chosen]
        if not len(selected_targets):
            continue
        metrics = _metric_bundle(
            selected_targets,
            selected_scores,
            candidate.threshold,
            selected_groups,
            bootstrap_samples,
            seed + len(rows) + 1,
        )
        rows.append(
            {
                "protocol": partition.name,
                "system": candidate.system,
                "strategy": candidate.strategy,
                "breakdown": breakdown,
                "value": value,
                "validation_auroc": _number(candidate.validation_auc),
                "seed": seed,
                "validation_operating_threshold": candidate.threshold,
                **metrics,
            }
        )
    return rows


def _metric_bundle(
    targets: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    groups: Sequence[str],
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    auc = _auc(targets, scores)
    tpr = _rate(targets == 1, scores >= threshold)
    fpr = _rate(targets == 0, scores >= threshold)
    auc_low, auc_high = _bootstrap_ci(
        targets, scores, groups, _auc, bootstrap_samples, seed
    )
    tpr_low, tpr_high = _bootstrap_ci(
        targets,
        scores,
        groups,
        lambda y, p: _rate(y == 1, p >= threshold),
        bootstrap_samples,
        seed + 1,
    )
    fpr_low, fpr_high = _bootstrap_ci(
        targets,
        scores,
        groups,
        lambda y, p: _rate(y == 0, p >= threshold),
        bootstrap_samples,
        seed + 2,
    )
    return {
        "auroc": _number(auc),
        "auroc_ci_low": _number(auc_low),
        "auroc_ci_high": _number(auc_high),
        "tpr_at_validation_target_fpr": _number(tpr),
        "tpr_ci_low": _number(tpr_low),
        "tpr_ci_high": _number(tpr_high),
        "fpr_at_operating_threshold": _number(fpr),
        "fpr_ci_low": _number(fpr_low),
        "fpr_ci_high": _number(fpr_high),
        "sample_size_images": len(targets),
        "sample_size_cards": len(set(groups)),
        "positive_images": int(np.sum(targets == 1)),
        "negative_images": int(np.sum(targets == 0)),
        "validation_target_fpr": TARGET_FPR,
    }


def _compare_candidates(
    fusion: FittedCandidate,
    single: FittedCandidate,
    records: Sequence[ManifestRecord],
    test_ids: np.ndarray,
    targets: np.ndarray,
    partition: Partition,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    groups = [records[index].group_id for index in test_ids]
    difference, low, high, cards = _paired_auc_delta(
        targets,
        fusion.test_scores,
        single.test_scores,
        groups,
        bootstrap_samples,
        seed + 17,
    )
    mcnemar_p, fusion_better, single_better = _mcnemar_exact(
        targets,
        fusion.test_scores >= fusion.threshold,
        single.test_scores >= single.threshold,
    )
    return {
        "protocol": partition.name,
        "fusion_system": fusion.system,
        "fusion_strategy": fusion.strategy,
        "best_single_system": single.system,
        "best_single_strategy": single.strategy,
        "fusion_auroc": _number(_auc(targets, fusion.test_scores)),
        "best_single_auroc": _number(_auc(targets, single.test_scores)),
        "delta_auroc_fusion_minus_single": _number(difference),
        "delta_auroc_ci_low": _number(low),
        "delta_auroc_ci_high": _number(high),
        "ci_excludes_zero": (
            low > 0 or high < 0 if low is not None and high is not None else ""
        ),
        "mcnemar_exact_p_at_validation_target_fpr": _number(mcnemar_p),
        "mcnemar_fusion_correct_single_wrong": fusion_better,
        "mcnemar_single_correct_fusion_wrong": single_better,
        "sample_size_images": len(targets),
        "sample_size_cards": cards,
        "validation_target_fpr": TARGET_FPR,
        "seed": seed,
    }


def _lightgbm_shap(
    candidate: FittedCandidate,
    module_rows: Sequence[Sequence[ModuleResult]],
    records: Sequence[ManifestRecord],
    test_ids: np.ndarray,
    partition: Partition,
    bootstrap_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    matrix, names = feature_matrix(
        [module_rows[int(index)] for index in test_ids],
        doc_types=[records[int(index)].doc_type for index in test_ids],
        module_names=candidate.module_names,
    )
    values = candidate.model.shap_values(matrix)
    if values.shape != (len(test_ids), len(names)):
        raise ValueError("LightGBM feature contribution dimensions do not match feature names")
    groups = [records[index].group_id for index in test_ids]
    rng = np.random.default_rng(seed + 83)
    group_indices = _group_indices(groups)
    rows = []
    for column, name in enumerate(names):
        absolute = np.abs(values[:, column])
        signed = values[:, column]
        absolute_low, absolute_high = _bootstrap_group_values(
            absolute, group_indices, bootstrap_samples, rng, np.mean
        )
        signed_low, signed_high = _bootstrap_group_values(
            signed, group_indices, bootstrap_samples, rng, np.mean
        )
        rows.append(
            {
                "protocol": partition.name,
                "strategy": candidate.strategy,
                "feature": name,
                "mean_absolute_shap": float(np.mean(absolute)),
                "mean_absolute_shap_ci_low": _number(absolute_low),
                "mean_absolute_shap_ci_high": _number(absolute_high),
                "mean_shap": float(np.mean(signed)),
                "mean_shap_ci_low": _number(signed_low),
                "mean_shap_ci_high": _number(signed_high),
                "sample_size_images": len(test_ids),
                "sample_size_cards": len(set(groups)),
                "seed": seed,
                "status": "completed",
                "reason": "",
            }
        )
    return rows


def _bootstrap_group_values(
    values: np.ndarray,
    indices: dict[str, np.ndarray],
    samples: int,
    rng: np.random.Generator,
    metric: Callable[[np.ndarray], float],
) -> tuple[float | None, float | None]:
    unique = sorted(indices)
    if not unique:
        return None, None
    estimates = []
    for _ in range(samples):
        selected_groups = rng.choice(unique, size=len(unique), replace=True)
        selected = np.concatenate([indices[str(group)] for group in selected_groups])
        estimates.append(float(metric(values[selected])))
    if not estimates:
        return None, None
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(low), float(high)


def _paired_auc_delta(
    targets: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    groups: Sequence[str],
    samples: int,
    seed: int,
) -> tuple[float | None, float | None, float | None, int]:
    difference = _auc(targets, first) - _auc(targets, second)
    if difference is None:
        return None, None, None, len(set(groups))
    rng = np.random.default_rng(seed)
    group_indices = _group_indices(groups)
    unique = sorted(group_indices)
    estimates: list[float] = []
    for _ in range(samples):
        selected_groups = rng.choice(unique, size=len(unique), replace=True)
        selected = np.concatenate([group_indices[str(group)] for group in selected_groups])
        if len(np.unique(targets[selected])) != 2:
            continue
        value = _auc(targets[selected], first[selected])
        other = _auc(targets[selected], second[selected])
        if value is not None and other is not None:
            estimates.append(value - other)
    if not estimates:
        return difference, None, None, len(unique)
    low, high = np.percentile(estimates, [2.5, 97.5])
    return difference, float(low), float(high), len(unique)


def _bootstrap_ci(
    targets: np.ndarray,
    scores: np.ndarray,
    groups: Sequence[str],
    metric: Callable[[np.ndarray, np.ndarray], float | None],
    samples: int,
    seed: int,
) -> tuple[float | None, float | None]:
    if metric(targets, scores) is None:
        return None, None
    rng = np.random.default_rng(seed)
    group_indices = _group_indices(groups)
    unique = sorted(group_indices)
    estimates: list[float] = []
    for _ in range(samples):
        selected_groups = rng.choice(unique, size=len(unique), replace=True)
        selected = np.concatenate([group_indices[str(group)] for group in selected_groups])
        estimate = metric(targets[selected], scores[selected])
        if estimate is not None and math.isfinite(estimate):
            estimates.append(float(estimate))
    if not estimates:
        return None, None
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(low), float(high)


def _group_indices(groups: Sequence[str]) -> dict[str, np.ndarray]:
    indices: dict[str, list[int]] = defaultdict(list)
    for index, group in enumerate(groups):
        indices[str(group)].append(index)
    return {group: np.asarray(values, dtype=int) for group, values in indices.items()}


def _operating_threshold(scores: np.ndarray, targets: np.ndarray) -> float:
    """Select the lowest validation threshold whose empirical FPR is within target."""
    negatives = np.asarray(scores, dtype=float)[np.asarray(targets) == 0]
    if not len(negatives):
        raise ValueError("validation set must contain genuine samples to set threshold")
    allowed = int(math.floor(TARGET_FPR * len(negatives)))
    candidates = sorted(set(float(value) for value in negatives))
    candidates.append(float(np.nextafter(max(candidates), np.inf)))
    valid = [
        threshold
        for threshold in candidates
        if int(np.sum(negatives >= threshold)) <= allowed
    ]
    return min(valid) if valid else float(np.nextafter(max(candidates), np.inf))


def _auc(targets: np.ndarray, scores: np.ndarray) -> float | None:
    """Compute AUROC with average ranks and no optional metrics dependency."""
    labels = np.asarray(targets, dtype=int)
    values = np.asarray(scores, dtype=float)
    positives = int(np.sum(labels == 1))
    negatives = int(np.sum(labels == 0))
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    rank_sum = float(ranks[labels == 1].sum())
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def _rate(mask: np.ndarray, predicted: np.ndarray) -> float | None:
    count = int(np.sum(mask))
    return float(np.sum(predicted & mask) / count) if count else None


def _mcnemar_exact(
    targets: np.ndarray, first_predictions: np.ndarray, second_predictions: np.ndarray
) -> tuple[float, int, int]:
    first_correct = np.asarray(first_predictions, dtype=bool) == np.asarray(targets, dtype=bool)
    second_correct = np.asarray(second_predictions, dtype=bool) == np.asarray(targets, dtype=bool)
    first_better = int(np.sum(first_correct & ~second_correct))
    second_better = int(np.sum(second_correct & ~first_correct))
    discordant = first_better + second_better
    if discordant == 0:
        return 1.0, first_better, second_better
    tail = min(first_better, second_better)
    probability = sum(math.comb(discordant, index) for index in range(tail + 1)) / (
        2**discordant
    )
    return min(1.0, 2 * probability), first_better, second_better


def _best_candidate(candidates: Sequence[FittedCandidate]) -> FittedCandidate | None:
    available = [candidate for candidate in candidates if candidate.validation_auc is not None]
    return max(available, key=lambda candidate: candidate.validation_auc) if available else None


def _labels(records: Sequence[ManifestRecord], indices: Sequence[int]) -> np.ndarray:
    return np.asarray([records[int(index)].label == "forged" for index in indices], dtype=int)


def _normalize_records(records: Sequence[ManifestRecord]) -> list[ManifestRecord]:
    return [replace(record, path=str(Path(record.path).resolve())) for record in records]


def _validate_records(records: Sequence[ManifestRecord]) -> None:
    if not records:
        raise ValueError("manifest must contain records")
    paths: set[str] = set()
    for record in records:
        if not record.group_id.strip():
            raise ValueError(f"record has no physical-card group_id: {record.path}")
        if record.path in paths:
            raise ValueError(f"duplicate image path in manifest: {record.path}")
        paths.add(record.path)
    types_by_group: dict[str, set[str]] = defaultdict(set)
    for record in records:
        types_by_group[record.group_id].add(record.doc_type)
    mixed = sorted(group for group, types in types_by_group.items() if len(types) > 1)
    if mixed:
        raise ValueError(f"physical-card groups contain multiple document types: {mixed[:10]}")


def _load_cache(
    cache_path: str | Path, records: Sequence[ManifestRecord]
) -> list[list[ModuleResult]]:
    payload = json.loads(Path(cache_path).read_text(encoding="utf-8"))
    cached_records = payload.get("records")
    if not isinstance(cached_records, list) or len(cached_records) != len(records):
        raise ValueError(
            "module cache has no aligned record metadata; regenerate it with "
            "scripts/cache_module_outputs.py --manifest"
        )
    alignment_fields = ("path", "doc_type", "label", "attack_type", "source", "group_id")
    for index, (cached, current) in enumerate(zip(cached_records, records, strict=True)):
        if any(cached.get(field, "") != getattr(current, field) for field in alignment_fields):
            raise ValueError(f"module cache record alignment differs at row {index}")
    if payload.get("labels") != [int(record.label == "forged") for record in records]:
        raise ValueError("module cache labels do not match the manifest")
    rows = payload.get("rows")
    if not isinstance(rows, list) or len(rows) != len(records):
        raise ValueError("module cache rows do not match the manifest length")
    parsed: list[list[ModuleResult]] = []
    for row_index, row in enumerate(rows):
        if not isinstance(row, list):
            raise ValueError(f"module cache row {row_index} is not a list")
        results = []
        for item in row:
            results.append(
                ModuleResult(
                    name=item["name"],
                    score=item.get("score"),
                    confidence=float(item.get("confidence", 0.0)),
                    available=bool(item.get("available", False)),
                    reasons=item.get("reasons", []),
                    details=item.get("details", {}),
                    evidence_status=item.get("evidence_status", "ran"),
                )
            )
        names = {result.name for result in results}
        if not set(BASE_MODULES).issubset(names):
            raise ValueError(
                f"module cache row {row_index} is missing RQ1 outputs: {BASE_MODULES}"
            )
        for module_name in PRETRAINED_MODULES:
            if module_name not in names:
                results.append(
                    ModuleResult(
                        module_name,
                        None,
                        0.0,
                        available=False,
                        reasons=[
                            "pretrained output not cached; regenerate with "
                            "scripts/cache_module_outputs.py"
                        ],
                        evidence_status=EvidenceStatus.NOT_RUN,
                    )
                )
        parsed.append(results)
    return parsed


def _validate_patch_provenance(
    module_rows: Sequence[Sequence[ModuleResult]],
    records: Sequence[ManifestRecord],
) -> tuple[list[list[ModuleResult]], str]:
    """Exclude cached patch scores unless checkpoint training groups are verifiable."""
    available = [
        result
        for row in module_rows
        for result in row
        if result.name == "patch_forensics" and result.available
    ]
    if not available:
        return [list(row) for row in module_rows], "patch detector outputs unavailable"
    first_details = available[0].details
    training_groups = first_details.get("training_group_ids")
    training_seeds = first_details.get("training_seeds")
    reason = ""
    if not isinstance(training_groups, list) or not training_groups:
        reason = "patch checkpoint has no recorded training group IDs"
    elif not isinstance(training_seeds, list) or not training_seeds:
        reason = "patch checkpoint has no recorded training seeds"
    elif any(
        result.details.get("training_group_ids") != training_groups
        or result.details.get("training_seeds") != training_seeds
        for result in available
    ):
        reason = "patch checkpoint provenance differs between cached rows"
    elif set(str(group) for group in training_groups) & {
        record.group_id for record in records
    }:
        reason = "patch checkpoint training groups overlap the RQ1 evaluation manifest"
    elif any(record.source == "synthetic" and not record.seed for record in records):
        reason = "synthetic manifest rows need seeds to verify patch checkpoint independence"
    elif any(
        record.source == "real"
        and record.location.casefold().replace("_", "-") not in {"midv2020", "midv-2020"}
        and not record.seed
        for record in records
    ):
        reason = (
            "printed mock-capture rows need their source-card seeds "
            "to verify patch independence"
        )
    else:
        used_seeds = {str(record.seed) for record in records if record.seed}
        if used_seeds & {str(seed) for seed in training_seeds}:
            reason = "patch checkpoint training seeds overlap the RQ1 evaluation manifest"
    if not reason:
        return [list(row) for row in module_rows], "independent synthetic patch checkpoint verified"

    unavailable_rows = []
    for row in module_rows:
        unavailable_row = []
        for result in row:
            if result.name != "patch_forensics" or not result.available:
                unavailable_row.append(result)
                continue
            unavailable_row.append(
                ModuleResult(
                    result.name,
                    None,
                    0.0,
                    available=False,
                    reasons=[reason],
                    details=result.details,
                    evidence_status=EvidenceStatus.NOT_RUN,
                )
            )
        unavailable_rows.append(unavailable_row)
    return unavailable_rows, f"patch detector excluded: {reason}"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    if not fieldnames:
        fieldnames = ["status", "reason"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_not_run(output: Path, reason: str, seed: int = 42) -> None:
    protocol = {"protocol": "", "status": "not yet run", "reason": reason, "seed": seed}
    _write_csv(output / "protocols.csv", [protocol])
    _write_model_provenance(output, [], seed, None, None, not_run=True)
    _write_summary(output, [], [protocol])
    print(f"RQ1 not yet run: {reason}")


def _write_model_provenance(
    output: Path,
    module_rows: Sequence[Sequence[ModuleResult]],
    seed: int,
    resnet50_weights: str | Path | None,
    mobilenet_v2_weights: str | Path | None,
    *,
    not_run: bool = False,
    skip_cnn: bool = False,
) -> None:
    """Record actual package/checkpoint provenance without exposing local paths."""
    patch = next(
        (
            result
            for row in module_rows
            for result in row
            if result.name == "patch_forensics" and result.details
        ),
        None,
    )
    patch_training = (
        str(patch.details.get("trained_on", "checkpoint unavailable"))
        if patch
        else "not yet run"
    )
    rows = [
        _provenance_row(
            "ResNet50 fine-tune",
            "torchvision.models.resnet50; caller-supplied local ImageNet checkpoint",
            f"torchvision {_package_version('torchvision')}; {_checkpoint_id(resnet50_weights)}",
            "Verify the licence for the exact local checkpoint before use.",
            "Synthetic train split in the shared RQ1 manifest.",
            seed,
            "not yet run"
            if not_run
            else "explicitly skipped"
            if skip_cnn
            else "configured"
            if resnet50_weights
            else "not configured",
        ),
        _provenance_row(
            "MobileNetV2 fine-tune",
            "torchvision.models.mobilenet_v2; caller-supplied local ImageNet checkpoint",
            f"torchvision {_package_version('torchvision')}; "
            f"{_checkpoint_id(mobilenet_v2_weights)}",
            "Verify the licence for the exact local checkpoint before use.",
            "Synthetic train split in the shared RQ1 manifest.",
            seed,
            "not yet run"
            if not_run
            else "explicitly skipped"
            if skip_cnn
            else "configured"
            if mobilenet_v2_weights
            else "not configured",
        ),
        _provenance_row(
            "Patch forensic detector",
            "DocScreen PatchForensicsModule; local LightGBM checkpoint",
            f"LightGBM {_package_version('lightgbm')}; {patch_training}",
            "Checkpoint redistribution terms are not specified; verify before use.",
            "Synthetic-only checkpoint; training group IDs and seeds are required and checked.",
            patch.details.get("seed", "not recorded") if patch else "not yet run",
            "not yet run" if not module_rows else "cached; protocol checks recorded separately",
        ),
        _provenance_row(
            "OCR plus rules",
            "EasyOCR local inference plus DocScreen field rules",
            f"EasyOCR {_package_version('easyocr')}; model file version not exposed",
            "Verify EasyOCR package and local model-file terms before use.",
            "Fixed cached inference; calibration uses validation data only.",
            "not applicable",
            "not yet run" if not_run else "cached or explicitly unavailable",
        ),
        _provenance_row(
            "Quality",
            "DocScreen QualityModule",
            f"OpenCV {cv2.__version__}",
            "Repository code and OpenCV dependency terms.",
            "Fixed quality assessment; no training split is used.",
            "not applicable",
            "not yet run" if not_run else "cached",
        ),
        _provenance_row(
            "Classical forensics",
            "DocScreen ClassicalForensicsModule",
            f"OpenCV {cv2.__version__}",
            "Repository code and OpenCV dependency terms; verify checkpoint-free use.",
            "Fixed deterministic feature extraction.",
            "not applicable",
            "not yet run" if not_run else "cached",
        ),
        _provenance_row(
            "Layout",
            "DocScreen LayoutModule with local templates",
            "Template version is read from local template files",
            "Repository code and any template-specific terms must be verified.",
            "Fixed template comparison; no evaluation labels are used for fitting.",
            "not applicable",
            "not yet run" if not_run else "cached or explicitly unavailable",
        ),
        _provenance_row(
            "QR/MRZ codes",
            "DocScreen CodesModule",
            "Repository implementation and local decoder dependencies",
            "Repository code and decoder dependency terms.",
            "Fixed code validation; no evaluation labels are used for fitting.",
            "not applicable",
            "not yet run" if not_run else "cached",
        ),
        _provenance_row(
            "Face",
            "DocScreen FaceModule",
            "No reference-selfie model is used in this experiment",
            "Any separately supplied face-model terms must be verified.",
            "Unavailable without paired reference-selfie records.",
            "not applicable",
            "not yet run" if not_run else "unavailable without reference selfies",
        ),
        _provenance_row(
            "Metadata",
            "DocScreen metadata inspection",
            f"Pillow {_package_version('Pillow')}",
            "Repository code and Pillow dependency terms.",
            "Fixed metadata inspection; no evaluation labels are used for fitting.",
            "not applicable",
            "not yet run" if not_run else "cached",
        ),
        _provenance_row(
            "Presentation",
            "DocScreen PresentationModule",
            f"OpenCV {cv2.__version__}",
            "Repository code and OpenCV dependency terms.",
            "Fixed feature extraction; no evaluation labels are used for fitting.",
            "not applicable",
            "not yet run" if not_run else "cached",
        ),
        _provenance_row(
            "Weighted-average fusion",
            "DocScreen WeightedAverageFusion",
            "Repository implementation",
            "Repository code terms; see repository licence.",
            "Synthetic train split; validation calibration and selection.",
            seed,
            "not yet run" if not_run else "configured",
        ),
        _provenance_row(
            "Logistic-regression fusion",
            "DocScreen LogisticRegressionFusion",
            f"scikit-learn {_package_version('scikit-learn')}",
            "scikit-learn BSD-3-Clause; see dependency licence.",
            "Synthetic train split; validation calibration and selection.",
            seed,
            "not yet run" if not_run else "configured",
        ),
        _provenance_row(
            "LightGBM fusion",
            "DocScreen LightGBMFusion",
            f"LightGBM {_package_version('lightgbm')}",
            "LightGBM MIT; see dependency licence.",
            "Synthetic train split; validation calibration and selection.",
            seed,
            "not yet run" if not_run else "configured or unavailable",
        ),
    ]
    pretrained_specs = (
        (
            "PaddleOCR",
            "PaddlePaddle/PaddleOCR 3.x, PP-OCRv5",
            f"PaddleOCR {_package_version('paddleocr')}",
            "Apache-2.0; verify local model-file terms.",
            "Zero-shot cached OCR evidence.",
            "paddleocr",
        ),
        (
            "TruFor",
            "Official GRIP-UNINA TruFor repository",
            "Local checkpoint version not recorded",
            "Non-commercial and nonprofit research only.",
            "Zero-shot cached forensic evidence.",
            "trufor",
        ),
        (
            "NGIML",
            "juhenes/ngiml CASIA2-EffNet-42.pt",
            "Local checkpoint version recorded in configs/default.yaml",
            "Apache-2.0 checkpoint; verify inference-repository terms.",
            "Zero-shot cached forensic evidence.",
            "ngiml",
        ),
        (
            "InsightFace buffalo_l",
            "InsightFace SCRFD/ArcFace",
            f"InsightFace {_package_version('insightface')}",
            "Non-commercial research only; verify upstream model terms.",
            "Zero-shot cached face evidence; no selfie in the RQ1 cache.",
            "insightface",
        ),
        (
            "PP-DocLayoutV3",
            "PaddlePaddle PP-DocLayoutV3",
            "Local checkpoint version 1.0",
            "Apache-2.0; use as secondary layout evidence.",
            "Zero-shot cached layout evidence.",
            "ppdoclayout",
        ),
    )
    for name, source, model_version, license_note, training_data, module_name in pretrained_specs:
        result = next(
            (
                item
                for module_row in module_rows
                for item in module_row
                if item.name == module_name
            ),
            None,
        )
        status = (
            "not yet run"
            if not_run or result is None
            else "cached"
            if result.available
            else f"not run: {'; '.join(result.reasons)}"
        )
        rows.append(
            _provenance_row(
                name,
                source,
                model_version,
                license_note,
                training_data,
                "not applicable",
                status,
            )
        )
    _write_csv(output / "model_provenance.csv", rows)


def _provenance_row(
    model: str,
    source: str,
    model_version: str,
    license_note: str,
    training_data: str,
    seed: Any,
    status: str,
) -> dict[str, Any]:
    return {
        "model": model,
        "source": source,
        "version_or_checkpoint": model_version,
        "license": license_note,
        "training_data": training_data,
        "seed": seed,
        "status": status,
    }


def _package_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


def _checkpoint_id(path: str | Path | None) -> str:
    if path is None:
        return "local checkpoint not supplied"
    checkpoint = Path(path)
    if not checkpoint.is_file():
        return f"checkpoint missing: {checkpoint.name}"
    digest = hashlib.sha256()
    with checkpoint.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"{checkpoint.name}; sha256={digest.hexdigest()}"


def _write_summary(
    output: Path, comparisons: Sequence[dict[str, Any]], protocols: Sequence[dict[str, Any]]
) -> None:
    completed = [row for row in protocols if row.get("status") == "completed"]
    lines = [
        "# RQ1: Fusion versus single systems",
        "",
    ]
    if not completed:
        reasons = sorted({str(row.get("reason", "")) for row in protocols if row.get("reason")})
        lines += [
            "**Status: not yet run.** No RQ1 metric results are available.",
            "",
            "Required local inputs or safety confirmations are not ready.",
        ]
        if reasons:
            lines += ["", *[f"- {reason}" for reason in reasons]]
        lines += [
            "",
            "No performance claim is made. The selected RQ1 claim remains unsupported until "
            "real results and card-level confidence intervals are present.",
            "",
        ]
        (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")
        return
    lines += [
        "**Status: results available.** Values below are derived from "
        "`comparisons.csv` and `protocols.csv`.",
        "",
        "| Protocol | Fusion | Best single | AUROC difference (95% CI) | CI excludes zero |",
        "|---|---|---|---:|---|",
    ]
    comparison_by_protocol = {str(row.get("protocol")): row for row in comparisons}
    for protocol in completed:
        comparison = comparison_by_protocol.get(str(protocol.get("protocol")))
        if not comparison:
            lines.append(
                f"| {protocol['protocol']} | not selected | not selected | "
                "not estimable | not estimable |"
            )
            continue
        interval = (
            f"{comparison.get('delta_auroc_ci_low')} to "
            f"{comparison.get('delta_auroc_ci_high')}"
        )
        lines.append(
            f"| {protocol['protocol']} | {comparison.get('fusion_system')} | "
            f"{comparison.get('best_single_system')} | "
            f"{comparison.get('delta_auroc_fusion_minus_single')} "
            f"({interval}) | {comparison.get('ci_excludes_zero')} |"
        )
    lines += ["", "Interpretation:"]
    for protocol in completed:
        comparison = comparison_by_protocol.get(str(protocol.get("protocol")))
        if not comparison:
            continue
        low = comparison.get("delta_auroc_ci_low")
        delta = comparison.get("delta_auroc_fusion_minus_single")
        if delta is None:
            interpretation = "the AUROC comparison is not estimable"
        elif float(delta) <= 0 or low is None or float(low) <= 0:
            interpretation = "fusion does not reliably beat the best single system"
        else:
            interpretation = "fusion beats the best single system with a CI above zero"
        lines.append(f"- {protocol['protocol']}: {interpretation}.")
    additions_path = output / "ablations.csv"
    if additions_path.is_file():
        with additions_path.open(newline="", encoding="utf-8") as handle:
            addition_rows = [
                row
                for row in csv.DictReader(handle)
                if row.get("added_module")
            ]
        if addition_rows:
            lines += [
                "",
                "Pretrained-model fusion additions (change versus the validation-selected "
                "base fusion):",
                "",
                "| Protocol | Added model | AUROC change (95% CI) | Test cards | Status |",
                "|---|---|---:|---:|---|",
            ]
            for row in addition_rows:
                delta = row.get("delta_auroc_vs_base") or "not estimable"
                interval = (
                    f"{row.get('delta_ci_low') or 'not estimable'} to "
                    f"{row.get('delta_ci_high') or 'not estimable'}"
                )
                lines.append(
                    f"| {row.get('protocol')} | {row.get('added_module')} | "
                    f"{delta} ({interval}) | {row.get('sample_size_cards', '—')} | "
                    f"{row.get('status')}: {row.get('reason') or 'completed'} |"
                )
    failed = [row for row in protocols if row.get("status") != "completed"]
    if failed:
        lines += ["", "Protocols not completed:"]
        lines.extend(
            f"- {row.get('protocol') or 'input validation'}: {row.get('reason') or 'not run'}."
            for row in failed
        )
    lines += [
        "",
        "All operating thresholds were selected on validation data. Confidence intervals and "
        "paired comparisons resample physical-card groups; test data were not used for model "
        "or strategy selection.",
        "",
    ]
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def _number(value: float | int | None) -> float | int | str:
    return "" if value is None else value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--cnn-epochs", type=int, default=5)
    parser.add_argument("--cnn-batch-size", type=int, default=8)
    parser.add_argument("--cnn-image-size", type=int, default=128)
    parser.add_argument("--cnn-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--skip-cnn",
        action="store_true",
        help="skip PyTorch baselines and run the CPU-only non-CNN systems",
    )
    parser.add_argument("--resnet50-weights", type=Path)
    parser.add_argument("--mobilenet-v2-weights", type=Path)
    parser.add_argument(
        "--confirm-mock-captures",
        action="store_true",
        help="confirm that real capture rows contain only contributor-printed mock cards",
    )
    parser.add_argument(
        "--accept-midv-license",
        action="store_true",
        help="confirm acceptance of the local MIDV-2020 release licence",
    )
    args = parser.parse_args()
    output = run_experiment(
        args.manifest,
        args.cache,
        args.output_dir,
        seed=args.seed,
        bootstrap_samples=args.bootstrap_samples,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
        cnn_epochs=args.cnn_epochs,
        cnn_batch_size=args.cnn_batch_size,
        cnn_image_size=args.cnn_image_size,
        cnn_device=args.cnn_device,
        skip_cnn=args.skip_cnn,
        resnet50_weights=args.resnet50_weights,
        mobilenet_v2_weights=args.mobilenet_v2_weights,
        confirm_mock_captures=args.confirm_mock_captures,
        accept_midv_license=args.accept_midv_license,
    )
    print(f"RQ1 artifacts: {output}")


if __name__ == "__main__":
    main()
