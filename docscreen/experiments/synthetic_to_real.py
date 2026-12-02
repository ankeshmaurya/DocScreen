"""Run the synthetic-to-real forensic evaluation using local data only."""

from __future__ import annotations

import argparse
import csv
import math
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from docscreen.data.adapters.idnet import IDNetAdapter
from docscreen.data.adapters.midv2020 import MIDV2020Adapter
from docscreen.data.degrade.simulators import (
    jpeg_recompression,
    printed_rephotographed,
    screen_capture,
)
from docscreen.data.loaders import _read_image
from docscreen.data.manifest import ManifestRecord, read_manifest
from docscreen.data.synthetic_dataset import ATTACKS, apply_attack, doc_type_for
from docscreen.data.synthetic_docs import make_document
from docscreen.forensics.patch_model import extract_features, grid_labels, image_score_from_grid

ROOT = Path(__file__).resolve().parents[2]
AUGMENTATIONS = ("print_scan", "moire", "perspective", "jpeg_chain", "lighting")
DEFAULT_RESULTS = ROOT / "results" / "synthetic_to_real"
DEFAULT_CAPTURE_MANIFEST = ROOT / "data" / "manifest.csv"
DEFAULT_MIDV_ROOT = ROOT / "data" / "raw" / "midv2020"
BOOTSTRAP_SAMPLES = 1000
TARGET_FPR = 0.05
POSITIVE_PATCH_FRACTION = 0.25
PATCHES_PER_CLASS_PER_IMAGE = 160
SMALL_GAP_LIMIT = 0.05
LARGE_GAP_LIMIT = 0.10


@dataclass(frozen=True)
class ImageExample:
    """Image and pixel-level label used during synthetic generation or loading."""

    record: ManifestRecord
    image: np.ndarray
    mask: np.ndarray


@dataclass(frozen=True)
class PreparedImage:
    """Image example with the patch features required by the forensic model."""

    record: ManifestRecord
    image: np.ndarray
    mask: np.ndarray
    features: np.ndarray
    grid_shape: tuple[int, int]
    work_shape: tuple[int, int]


def apply_domain_augmentations(
    image: np.ndarray,
    mask: np.ndarray,
    enabled: Iterable[str],
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply selected capture augmentations while keeping the pixel mask aligned."""
    selected = set(enabled)
    unknown = selected.difference(AUGMENTATIONS)
    if unknown:
        raise ValueError(f"unknown domain augmentations: {', '.join(sorted(unknown))}")
    output = np.asarray(image, dtype=np.uint8).copy()
    output_mask = (np.asarray(mask) > 0).astype(np.uint8, copy=True)
    if output.ndim != 3 or output.shape[2] != 3 or output_mask.shape != output.shape[:2]:
        raise ValueError("image must be RGB and mask dimensions must match the image")
    rng = np.random.default_rng(seed)

    if "print_scan" in selected:
        output = printed_rephotographed(output, severity=0.55, seed=seed)
    if "moire" in selected:
        output = screen_capture(output, severity=0.4)
    if "perspective" in selected:
        height, width = output.shape[:2]
        margin = max(1, int(min(height, width) * 0.035))
        source = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
        jitter = rng.uniform(-margin, margin, size=(4, 2)).astype(np.float32)
        transform = cv2.getPerspectiveTransform(source, source + jitter)
        output = cv2.warpPerspective(
            output, transform, (width, height), borderMode=cv2.BORDER_REPLICATE
        )
        output_mask = cv2.warpPerspective(
            output_mask,
            transform,
            (width, height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    if "jpeg_chain" in selected:
        bgr = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
        output = cv2.cvtColor(jpeg_recompression(bgr, severity=0.45), cv2.COLOR_BGR2RGB)
    if "lighting" in selected:
        height, width = output.shape[:2]
        x_gradient = np.linspace(
            rng.uniform(0.78, 0.95), rng.uniform(1.05, 1.22), width, dtype=np.float32
        )[None, :, None]
        y_gradient = np.linspace(
            rng.uniform(0.92, 1.08), rng.uniform(0.92, 1.08), height, dtype=np.float32
        )[:, None, None]
        output = np.clip(
            output.astype(np.float32) * x_gradient * y_gradient + rng.uniform(-8.0, 8.0),
            0,
            255,
        ).astype(np.uint8)
    return output, output_mask


def _synthetic_examples(seeds: Sequence[int], augmentations: Iterable[str]) -> list[ImageExample]:
    selected = set(augmentations)
    examples: list[ImageExample] = []
    for seed in seeds:
        for attack in (None, *ATTACKS):
            kind = doc_type_for(int(seed))
            document = make_document(int(seed), kind)
            if attack:
                attack_index = ATTACKS.index(attack) + 1
                attack_rng = np.random.default_rng(int(seed) * 31 + attack_index)
                image, mask = apply_attack(document, attack, attack_rng, int(seed))
            else:
                image = document.image
                mask = np.zeros(document.image.shape[:2], dtype=np.uint8)
            attack_name = attack or "none"
            augmentation_seed = int(seed) + (ATTACKS.index(attack) + 1 if attack else 0)
            image, mask = apply_domain_augmentations(
                image,
                mask,
                selected,
                seed=augmentation_seed,
            )
            examples.append(
                ImageExample(
                    ManifestRecord(
                        path=f"synthetic-{seed}-{attack_name}",
                        doc_type=kind,
                        label="genuine" if attack is None else "forged",
                        attack_type=attack_name,
                        source="synthetic",
                        group_id=f"synthetic-{seed}",
                        condition="synthetic_simulated",
                        location="synthetic_generator",
                        seed=str(seed),
                    ),
                    image,
                    mask,
                )
            )
    return examples


def _load_local_examples(
    records: Sequence[ManifestRecord], *, root: Path | None = None
) -> list[ImageExample]:
    examples: list[ImageExample] = []
    for record in records:
        image_path = Path(record.path)
        if not image_path.is_absolute() and root is not None:
            image_path = root / image_path
        image = _read_image(image_path)
        if image.ndim == 2:
            image = np.repeat(image[..., None], 3, axis=2)
        image = np.asarray(image[:, :, :3], dtype=np.uint8)
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        if record.mask_path:
            mask_path = Path(record.mask_path)
            if not mask_path.is_absolute() and root is not None:
                mask_path = root / mask_path
            if mask_path.suffix.lower() == ".npy":
                raw_mask = np.load(mask_path)
            else:
                raw_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if raw_mask is None:
                raise ValueError(f"could not read mask: {mask_path}")
            mask = cv2.resize(
                (np.asarray(raw_mask) > 0).astype(np.uint8),
                (image.shape[1], image.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        examples.append(ImageExample(record, image, mask))
    return examples


def _prepare_examples(examples: Sequence[ImageExample]) -> list[PreparedImage]:
    prepared = []
    for example in examples:
        features, grid_shape, work_shape = extract_features(example.image)
        if features.size == 0:
            raise ValueError(f"image is too small for patch analysis: {example.record.path}")
        prepared.append(
            PreparedImage(
                example.record,
                example.image,
                example.mask,
                features,
                grid_shape,
                work_shape,
            )
        )
    return prepared


def _read_masked_patch_rows(
    examples: Sequence[PreparedImage], *, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    feature_rows: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for example in examples:
        if (
            example.record.label == "forged"
            and not example.record.mask_path
            and example.record.source == "real"
        ):
            continue
        fractions = grid_labels(example.mask, example.work_shape)
        positive = np.flatnonzero(fractions >= POSITIVE_PATCH_FRACTION)
        negative = np.flatnonzero(fractions == 0)
        if len(positive):
            positive = rng.choice(
                positive, min(len(positive), PATCHES_PER_CLASS_PER_IMAGE), replace=False
            )
        if len(negative):
            negative = rng.choice(
                negative, min(len(negative), PATCHES_PER_CLASS_PER_IMAGE), replace=False
            )
        selected = np.concatenate((positive, negative)).astype(int)
        if not len(selected):
            continue
        feature_rows.append(example.features[selected])
        labels.append(
            np.concatenate(
                (
                    np.ones(len(positive), dtype=np.uint8),
                    np.zeros(len(negative), dtype=np.uint8),
                )
            )
        )
    if not feature_rows:
        raise ValueError("no patch labels were available for model training")
    x = np.concatenate(feature_rows).astype(np.float32, copy=False)
    y = np.concatenate(labels).astype(np.uint8, copy=False)
    if np.unique(y).size != 2:
        raise ValueError("patch training requires both genuine and forged-region patches")
    return x, y


def _fit_patch_model(
    training: Sequence[PreparedImage],
    validation: Sequence[PreparedImage],
    *,
    seed: int,
    rounds: int,
) -> tuple[Any, str]:
    try:
        import lightgbm as lgb
    except ImportError as error:
        raise RuntimeError(
            "LightGBM is required for RQ2; install the project 'ml' extra first"
        ) from error
    x, y = _read_masked_patch_rows(training, seed=seed)
    vx, vy = _read_masked_patch_rows(validation, seed=seed + 1)
    params = {
        "objective": "binary",
        "learning_rate": 0.08,
        "num_leaves": 31,
        "min_data_in_leaf": 15,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "verbosity": -1,
        "seed": seed,
        "feature_fraction_seed": seed,
        "bagging_seed": seed,
        "data_random_seed": seed,
        "deterministic": True,
        "force_col_wise": True,
        "num_threads": 1,
    }
    training_set = lgb.Dataset(x, label=y)
    validation_set = lgb.Dataset(vx, label=vy, reference=training_set)
    booster = lgb.train(
        params,
        training_set,
        num_boost_round=rounds,
        valid_sets=[validation_set],
        valid_names=["synthetic_validation"],
        callbacks=[lgb.early_stopping(max(1, min(25, rounds // 4)), verbose=False)],
    )
    return booster, lgb.__version__


def _patch_head_features(booster: Any, examples: Sequence[PreparedImage]) -> np.ndarray:
    if not examples:
        return np.empty((0, 8), dtype=np.float64)
    rows = []
    for example in examples:
        probabilities = np.asarray(booster.predict(example.features), dtype=np.float32)
        ordered = np.sort(probabilities)
        count = len(ordered)
        top_one = max(1, int(math.ceil(count * 0.01)))
        top_five = max(1, int(math.ceil(count * 0.05)))
        rows.append(
            [
                float(ordered.mean()),
                float(ordered.std()),
                float(ordered[-1]),
                float(np.quantile(ordered, 0.90)),
                float(np.quantile(ordered, 0.95)),
                float(ordered[-top_one:].mean()),
                float(ordered[-top_five:].mean()),
                image_score_from_grid(probabilities, example.grid_shape),
            ]
        )
    return np.asarray(rows, dtype=np.float64)


def _group_weights(records: Sequence[ManifestRecord]) -> np.ndarray:
    counts: dict[str, int] = defaultdict(int)
    for record in records:
        if not record.group_id:
            raise ValueError(f"record has no group_id: {record.path}")
        counts[record.group_id] += 1
    return np.asarray([1.0 / counts[record.group_id] for record in records], dtype=np.float64)


def _fit_score_head(
    features: np.ndarray,
    records: Sequence[ManifestRecord],
    *,
    seed: int,
) -> Any:
    try:
        from sklearn.linear_model import LogisticRegression
    except ImportError as error:
        raise RuntimeError(
            "scikit-learn is required for RQ2 score-head fitting; install the project 'ml' extra"
        ) from error
    labels = np.asarray([record.label == "forged" for record in records], dtype=np.uint8)
    if np.unique(labels).size != 2:
        raise ValueError("score-head training requires genuine and forged cards")
    head = LogisticRegression(solver="liblinear", max_iter=1000, random_state=seed)
    head.fit(features, labels, sample_weight=_group_weights(records))
    return head


def _score(head: Any, features: np.ndarray) -> np.ndarray:
    if not len(features):
        return np.empty(0, dtype=np.float64)
    return np.asarray(head.predict_proba(features)[:, 1], dtype=np.float64)


def select_validation_threshold(
    records: Sequence[ManifestRecord],
    scores: Sequence[float],
    *,
    target_fpr: float = TARGET_FPR,
) -> float:
    """Select the lowest threshold meeting the FPR target on validation genuines."""
    if not 0.0 <= target_fpr < 1.0:
        raise ValueError("target_fpr must be in [0, 1)")
    values = np.asarray(scores, dtype=np.float64)
    if len(records) != len(values):
        raise ValueError("records and scores must have the same length")
    negatives = values[np.asarray([record.label == "genuine" for record in records], dtype=bool)]
    if not len(negatives):
        raise ValueError("threshold calibration requires genuine validation cards")
    candidates = np.unique(negatives)
    valid = [float(value) for value in candidates if np.mean(negatives >= value) <= target_fpr]
    return min(valid) if valid else float(np.nextafter(negatives.max(), np.inf))


def _auroc(targets: np.ndarray, scores: np.ndarray) -> float:
    positives = scores[targets]
    negatives = scores[~targets]
    if not len(positives) or not len(negatives):
        return float("nan")
    comparisons = (positives[:, None] > negatives[None, :]).sum()
    ties = (positives[:, None] == negatives[None, :]).sum()
    return float((comparisons + 0.5 * ties) / (len(positives) * len(negatives)))


def _sample_group_indices(
    records: Sequence[ManifestRecord], rng: np.random.Generator
) -> np.ndarray:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        grouped[record.group_id].append(index)
    group_ids = sorted(grouped)
    selected = rng.integers(0, len(group_ids), size=len(group_ids))
    return np.asarray(
        [index for selection in selected for index in grouped[group_ids[int(selection)]]],
        dtype=int,
    )


def _metric_values(
    records: Sequence[ManifestRecord], scores: Sequence[float], threshold: float
) -> dict[str, float]:
    labels = np.asarray([record.label == "forged" for record in records], dtype=bool)
    probabilities = np.asarray(scores, dtype=np.float64)
    if len(labels) != len(probabilities):
        raise ValueError("records and scores must have the same length")
    predicted = probabilities >= threshold
    positive_count = int(labels.sum())
    negative_count = int((~labels).sum())
    return {
        "auroc": _auroc(labels, probabilities),
        "tpr_at_5pct_fpr": (
            float(np.logical_and(predicted, labels).sum() / positive_count)
            if positive_count
            else float("nan")
        ),
        "fpr_at_operating_threshold": (
            float(np.logical_and(predicted, ~labels).sum() / negative_count)
            if negative_count
            else float("nan")
        ),
    }


def _bootstrap_metric(
    records: Sequence[ManifestRecord],
    scores: Sequence[float],
    threshold: float,
    metric_name: str,
    *,
    seed: int,
    samples: int,
) -> tuple[float, float, int]:
    rng = np.random.default_rng(seed)
    values = np.asarray(scores, dtype=np.float64)
    estimates = []
    for _ in range(samples):
        indexes = _sample_group_indices(records, rng)
        estimate = _metric_values(
            [records[index] for index in indexes], values[indexes], threshold
        )[metric_name]
        if math.isfinite(estimate):
            estimates.append(estimate)
    if not estimates:
        return float("nan"), float("nan"), 0
    return (
        float(np.percentile(estimates, 2.5)),
        float(np.percentile(estimates, 97.5)),
        len(estimates),
    )


def _metric_row(
    model: str,
    evaluation_set: str,
    records: Sequence[ManifestRecord],
    scores: Sequence[float],
    threshold: float,
    *,
    seed: int,
    bootstrap_samples: int,
    breakdown: str = "overall",
    category: str = "all",
) -> dict[str, Any]:
    values = _metric_values(records, scores, threshold)
    label_values = [record.label for record in records]
    row: dict[str, Any] = {
        "model": model,
        "evaluation_set": evaluation_set,
        "breakdown": breakdown,
        "category": category,
        "bootstrap_unit": "physical_card",
        "bootstrap_seed": seed,
        "n_images": len(records),
        "n_cards": len({record.group_id for record in records}),
        "n_genuine_cards": len(
            {record.group_id for record in records if record.label == "genuine"}
        ),
        "n_forged_cards": len({record.group_id for record in records if record.label == "forged"}),
        "n_genuine_images": label_values.count("genuine"),
        "n_forged_images": label_values.count("forged"),
        "operating_threshold": threshold,
        "threshold_source": "synthetic_validation_genuine_cards",
        "target_fpr": TARGET_FPR,
    }
    row.update(values)
    for metric_name in ("auroc", "tpr_at_5pct_fpr", "fpr_at_operating_threshold"):
        low, high, valid = _bootstrap_metric(
            records,
            scores,
            threshold,
            metric_name,
            seed=seed + sum(ord(char) for char in metric_name),
            samples=bootstrap_samples,
        )
        row[f"{metric_name}_ci_low"] = low
        row[f"{metric_name}_ci_high"] = high
        row[f"{metric_name}_bootstrap_valid"] = valid
    return row


def _evaluation_rows(
    model: str,
    evaluation_set: str,
    records: Sequence[ManifestRecord],
    scores: Sequence[float],
    threshold: float,
    *,
    seed: int,
    bootstrap_samples: int,
) -> list[dict[str, Any]]:
    rows = [
        _metric_row(
            model,
            evaluation_set,
            records,
            scores,
            threshold,
            seed=seed,
            bootstrap_samples=bootstrap_samples,
        )
    ]
    attacks_present = sorted(
        {
            record.attack_type
            for record in records
            if record.label == "forged" and record.attack_type != "none"
        }
    )
    for attack in attacks_present:
        selected = [
            index
            for index, record in enumerate(records)
            if record.label == "genuine"
            or (record.label == "forged" and record.attack_type == attack)
        ]
        rows.append(
            _metric_row(
                model,
                evaluation_set,
                [records[index] for index in selected],
                [scores[index] for index in selected],
                threshold,
                seed=seed,
                bootstrap_samples=bootstrap_samples,
                breakdown="attack",
                category=attack,
            )
        )
    metadata_breakdowns = (
        ("capture_condition", "condition"),
        ("device", "device"),
        ("lighting", "lighting"),
        ("distance", "distance"),
    )
    for breakdown, field in metadata_breakdowns:
        categories = sorted({getattr(record, field).strip() or "unspecified" for record in records})
        for category in categories:
            selected = [
                index
                for index, record in enumerate(records)
                if (getattr(record, field).strip() or "unspecified") == category
            ]
            rows.append(
                _metric_row(
                    model,
                    evaluation_set,
                    [records[index] for index in selected],
                    [scores[index] for index in selected],
                    threshold,
                    seed=seed,
                    bootstrap_samples=bootstrap_samples,
                    breakdown=breakdown,
                    category=category,
                )
            )
    return rows


def _group_bootstrap_auc(
    records: Sequence[ManifestRecord],
    scores: Sequence[float],
    rng: np.random.Generator,
) -> float:
    indexes = _sample_group_indices(records, rng)
    labels = np.asarray([records[index].label == "forged" for index in indexes], dtype=bool)
    return _auroc(labels, np.asarray(scores, dtype=np.float64)[indexes])


def _gap_estimate(
    synthetic_records: Sequence[ManifestRecord],
    synthetic_scores: Sequence[float],
    real_records: Sequence[ManifestRecord],
    real_scores: Sequence[float],
    *,
    seed: int,
    bootstrap_samples: int,
) -> tuple[float, float, float, int]:
    synthetic_labels = np.asarray(
        [record.label == "forged" for record in synthetic_records], dtype=bool
    )
    real_labels = np.asarray([record.label == "forged" for record in real_records], dtype=bool)
    point = _auroc(synthetic_labels, np.asarray(synthetic_scores)) - _auroc(
        real_labels, np.asarray(real_scores)
    )
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(bootstrap_samples):
        synthetic_auc = _group_bootstrap_auc(synthetic_records, synthetic_scores, rng)
        real_auc = _group_bootstrap_auc(real_records, real_scores, rng)
        if math.isfinite(synthetic_auc) and math.isfinite(real_auc):
            estimates.append(synthetic_auc - real_auc)
    if not estimates:
        return point, float("nan"), float("nan"), 0
    return (
        point,
        float(np.percentile(estimates, 2.5)),
        float(np.percentile(estimates, 97.5)),
        len(estimates),
    )


def _domain_gap_row(
    model: str,
    synthetic_records: Sequence[ManifestRecord],
    synthetic_scores: Sequence[float],
    real_records: Sequence[ManifestRecord],
    real_scores: Sequence[float],
    *,
    seed: int,
    bootstrap_samples: int,
) -> dict[str, Any]:
    gap, low, high, valid = _gap_estimate(
        synthetic_records,
        synthetic_scores,
        real_records,
        real_scores,
        seed=seed,
        bootstrap_samples=bootstrap_samples,
    )
    return {
        "model": model,
        "evaluation_set": "synthetic_minus_real_capture",
        "breakdown": "domain_gap",
        "category": "auroc",
        "n_synthetic_cards": len({record.group_id for record in synthetic_records}),
        "n_real_capture_cards": len({record.group_id for record in real_records}),
        "n_synthetic_images": len(synthetic_records),
        "n_real_capture_images": len(real_records),
        "bootstrap_unit": "physical_card",
        "bootstrap_seed": seed,
        "synthetic_auroc": _auroc(
            np.asarray([record.label == "forged" for record in synthetic_records]),
            np.asarray(synthetic_scores),
        ),
        "real_capture_auroc": _auroc(
            np.asarray([record.label == "forged" for record in real_records]),
            np.asarray(real_scores),
        ),
        "synthetic_minus_real_auroc": gap,
        "gap_ci_low": low,
        "gap_ci_high": high,
        "bootstrap_valid": valid,
        "small_gap_max_abs": SMALL_GAP_LIMIT,
        "large_gap_min_abs": LARGE_GAP_LIMIT,
    }


def _partition_real_groups(
    records: Sequence[ManifestRecord],
    *,
    seed: int,
    test_fraction: float,
) -> tuple[list[ManifestRecord], list[ManifestRecord]]:
    """Split real captures by card group, stratifying groups by their label sets."""
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("real_test_fraction must be between 0 and 1")
    if any(not record.group_id for record in records):
        raise ValueError("every real capture must have a physical-card group_id")
    groups: dict[str, list[ManifestRecord]] = defaultdict(list)
    for record in records:
        groups[record.group_id].append(record)
    strata: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for group_id, group_records in groups.items():
        strata[tuple(sorted({record.label for record in group_records}))].append(group_id)
    rng = np.random.default_rng(seed)
    test_groups: set[str] = set()
    for group_ids in strata.values():
        shuffled = list(group_ids)
        rng.shuffle(shuffled)
        if len(shuffled) == 1:
            count = 1
        else:
            count = min(len(shuffled) - 1, max(1, int(round(len(shuffled) * test_fraction))))
        test_groups.update(shuffled[:count])
    training = [record for record in records if record.group_id not in test_groups]
    testing = [record for record in records if record.group_id in test_groups]
    if not {"genuine", "forged"}.issubset({record.label for record in testing}):
        raise ValueError("held-out real-capture test cards must include genuine and forged labels")
    if not training:
        raise ValueError("at least one real-capture card must remain for the few-shot pool")
    return training, testing


def _assert_disjoint_groups(named_records: dict[str, Sequence[ManifestRecord]]) -> None:
    names = list(named_records)
    group_sets = {
        name: {record.group_id for record in records if record.group_id}
        for name, records in named_records.items()
    }
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            overlap = group_sets[left].intersection(group_sets[right])
            if overlap:
                raise ValueError(f"group leakage between {left} and {right}: {sorted(overlap)[:5]}")


def _metric_values_with_ci(
    model: str,
    dataset: str,
    records: Sequence[ManifestRecord],
    scores: Sequence[float],
    threshold: float,
    *,
    seed: int,
    bootstrap_samples: int,
) -> dict[str, Any]:
    row = _metric_row(
        model,
        dataset,
        records,
        scores,
        threshold,
        seed=seed,
        bootstrap_samples=bootstrap_samples,
    )
    return row


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"refusing to write an empty results CSV: {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _classification(gap_low: float, gap_high: float) -> str:
    if not (math.isfinite(gap_low) and math.isfinite(gap_high)):
        return "inconclusive"
    if gap_low >= -SMALL_GAP_LIMIT and gap_high <= SMALL_GAP_LIMIT:
        return "small"
    if gap_low > LARGE_GAP_LIMIT or gap_high < -LARGE_GAP_LIMIT:
        return "large"
    return "inconclusive"


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _format_result(value: str | float | None) -> str:
    if value is None or value == "":
        return "not estimable"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{number:.3f}" if math.isfinite(number) else "not estimable"


def _write_summary(output_dir: Path, *, completed: bool, missing: Sequence[str] = ()) -> None:
    path = output_dir / "summary.md"
    output_dir.mkdir(parents=True, exist_ok=True)
    if not completed:
        lines = [
            "# Synthetic-to-real evaluation",
            "",
            "**Status: not yet run.** No evaluation metrics are reported.",
            "",
            "**Synthetic-to-real gap classification: not yet run.** "
            "There is no sample size to assess.",
            "",
            "To run, provide the local printed-mock-card capture manifest, accept the MIDV-2020 "
            "licence, confirm the captures contain only contributor-printed mock cards, and "
            "place the MIDV-2020 photos/scans in a local folder.",
        ]
        if missing:
            lines.extend(("", "Unavailable prerequisites:"))
            lines.extend(f"- {item}" for item in missing)
        if any(output_dir.glob("synthetic_real_domain_*.csv")):
            lines.extend(
                (
                    "",
                    "Existing result CSVs were retained and were not regenerated by this run.",
                )
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    metrics_path = output_dir / "synthetic_real_domain_metrics.csv"
    fewshot_path = output_dir / "synthetic_real_domain_fewshot.csv"
    metrics = _read_csv_rows(metrics_path)
    gap_rows = [
        row
        for row in metrics
        if row.get("breakdown") == "domain_gap" and row.get("model") == "patch-lightgbm"
    ]
    main_real = next(
        (
            row
            for row in metrics
            if row.get("model") == "patch-lightgbm"
            and row.get("evaluation_set") == "real_capture_test"
            and row.get("breakdown") == "overall"
        ),
        {},
    )
    midv = next(
        (
            row
            for row in metrics
            if row.get("model") == "patch-lightgbm"
            and row.get("evaluation_set") == "midv2020_photos_scans"
            and row.get("breakdown") == "overall"
        ),
        {},
    )
    lines = [
        "# Synthetic-to-real evaluation",
        "",
        "**Status: completed.** The measurements below are read from the generated result CSVs.",
    ]
    if gap_rows:
        gap = gap_rows[0]
        category = _classification(
            float(gap.get("gap_ci_low", "nan")), float(gap.get("gap_ci_high", "nan"))
        )
        lines.extend(
            (
                "",
                f"**Synthetic-to-real AUROC gap: {category}.**",
                "The gap is synthetic-test AUROC minus real-capture-test AUROC; its interval "
                "resamples physical/source-card groups independently in each domain.",
                f"- Gap: {_format_result(gap.get('synthetic_minus_real_auroc'))}",
                f"- 95% bootstrap CI: {_format_result(gap.get('gap_ci_low'))} to "
                f"{_format_result(gap.get('gap_ci_high'))}",
                f"- Synthetic cards: {gap.get('n_synthetic_cards', 'not estimable')}",
                f"- Real-capture test cards: {gap.get('n_real_capture_cards', 'not estimable')}",
                f"- Valid bootstrap replicates: {gap.get('bootstrap_valid', 'not estimable')}",
            )
        )
    else:
        lines.extend(
            ("", "**Synthetic-to-real AUROC gap: inconclusive.** No valid gap row was written.")
        )
    lines.extend(
        (
            "",
            "The operating threshold is selected from genuine synthetic validation cards only. "
            "MIDV-2020 is genuine-only and is used only for false-alarm measurement; its AUROC "
            "and TPR are not estimable.",
            f"- Real-capture test cards: {main_real.get('n_cards', 'not estimable')}",
            f"- Real-capture test images: {main_real.get('n_images', 'not estimable')}",
            f"- MIDV-2020 cards: {midv.get('n_cards', 'not estimable')}",
            f"- MIDV-2020 false-alarm rate at the operating threshold: "
            f"{_format_result(midv.get('fpr_at_operating_threshold'))}",
            "",
            "Per-attack, capture-condition, few-shot, and augmentation-ablation measurements are "
            "in the CSV files in this directory. The few-shot gap plot is "
            "`synthetic_real_domain_fewshot_gap.svg`.",
            "",
            "Files:",
            "- `synthetic_real_domain_metrics.csv`",
            "- `synthetic_real_domain_fewshot.csv`",
            "- `synthetic_real_domain_augmentation_ablation.csv`",
            "- `synthetic_real_domain_models.csv`",
        )
    )
    if fewshot_path.is_file():
        lines.append("- `synthetic_real_domain_fewshot_gap.svg`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_gap_plot(rows: Sequence[dict[str, Any]], path: Path) -> None:
    """Write a dependency-free SVG of the few-shot gap and per-draw card CIs."""
    by_k: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_k[int(row["k_real_cards"])].append(row)
    width, height = 720, 440
    left, right, top, bottom = 78, 28, 38, 72
    plot_width, plot_height = width - left - right, height - top - bottom
    values = [
        float(value)
        for row in rows
        for value in (row.get("gap_ci_low"), row.get("gap_ci_high"), row.get("gap_auroc"))
        if value is not None and math.isfinite(float(value))
    ]
    low = min(values, default=-1.0)
    high = max(values, default=1.0)
    padding = max((high - low) * 0.12, 0.05)
    low, high = low - padding, high + padding

    def y_coordinate(value: float) -> float:
        return top + (high - value) / (high - low) * plot_height

    ks = sorted(by_k)
    x_coordinates = {
        k: left + (plot_width / max(1, len(ks) - 1)) * index for index, k in enumerate(ks)
    }
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" '
        f'y2="{top + plot_height}" stroke="#333"/>',
        f'<text x="{width / 2}" y="{height - 16}" text-anchor="middle" '
        'font-family="sans-serif" font-size="14">Real cards used for few-shot refit</text>',
        f'<text x="{width / 2}" y="20" text-anchor="middle" '
        'font-family="sans-serif" font-size="12">Bars span card-bootstrap CIs across draws</text>',
        f'<text x="20" y="{top + plot_height / 2}" text-anchor="middle" '
        'font-family="sans-serif" font-size="14" '
        f'transform="rotate(-90 20 {top + plot_height / 2})">Synthetic - real AUROC</text>',
    ]
    for k in ks:
        selected = by_k[k]
        points = [float(row["gap_auroc"]) for row in selected if row.get("gap_auroc") is not None]
        lows = [float(row["gap_ci_low"]) for row in selected if row.get("gap_ci_low") is not None]
        highs = [
            float(row["gap_ci_high"]) for row in selected if row.get("gap_ci_high") is not None
        ]
        if not points:
            continue
        x = x_coordinates[k]
        mean = float(np.mean(points))
        y_low = y_coordinate(min(lows, default=mean))
        y_high = y_coordinate(max(highs, default=mean))
        y = y_coordinate(mean)
        elements.extend(
            (
                f'<line x1="{x:.1f}" y1="{y_low:.1f}" x2="{x:.1f}" y2="{y_high:.1f}" '
                'stroke="#1665a8" stroke-width="2"/>',
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#1665a8"/>',
                f'<text x="{x:.1f}" y="{top + plot_height + 24}" text-anchor="middle" '
                f'font-family="sans-serif" font-size="12">{k}</text>',
            )
        )
    elements.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(elements), encoding="utf-8")


def _write_not_yet_run_summary(output_dir: Path, missing: Sequence[str]) -> None:
    _write_summary(output_dir, completed=False, missing=missing)


def _fit_variant(
    variant: str,
    augmentation_set: set[str],
    train_seeds: Sequence[int],
    validation_seeds: Sequence[int],
    test_seeds: Sequence[int],
    idnet_examples: Sequence[PreparedImage],
    real_training: Sequence[PreparedImage],
    real_test: Sequence[PreparedImage],
    midv_examples: Sequence[PreparedImage],
    *,
    seed: int,
    bootstrap_samples: int,
    rounds: int,
    retain_bundle: bool,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any] | None,
    str,
]:
    train = _prepare_examples(_synthetic_examples(train_seeds, augmentation_set))
    validation = _prepare_examples(_synthetic_examples(validation_seeds, augmentation_set))
    test = _prepare_examples(_synthetic_examples(test_seeds, augmentation_set))
    patch_training = [*train, *idnet_examples]
    booster, model_version = _fit_patch_model(patch_training, validation, seed=seed, rounds=rounds)

    train_head_features = _patch_head_features(booster, train)
    train_head_records = [item.record for item in train]
    idnet_head_features = _patch_head_features(booster, idnet_examples)
    idnet_head_records = [item.record for item in idnet_examples]
    all_head_features = np.concatenate((train_head_features, idnet_head_features))
    all_head_records = [*train_head_records, *idnet_head_records]
    head = _fit_score_head(all_head_features, all_head_records, seed=seed)

    validation_head_features = _patch_head_features(booster, validation)
    validation_records = [item.record for item in validation]
    validation_scores = _score(head, validation_head_features)
    threshold = select_validation_threshold(validation_records, validation_scores)

    test_head_features = _patch_head_features(booster, test)
    test_records = [item.record for item in test]
    test_scores = _score(head, test_head_features)
    real_train_head_features = _patch_head_features(booster, real_training)
    real_train_records = [item.record for item in real_training]
    real_test_head_features = _patch_head_features(booster, real_test)
    real_test_records = [item.record for item in real_test]
    real_test_scores = _score(head, real_test_head_features)
    midv_head_features = _patch_head_features(booster, midv_examples)
    midv_records = [item.record for item in midv_examples]
    midv_scores = _score(head, midv_head_features)

    metrics = []
    metrics.extend(
        _evaluation_rows(
            "patch-lightgbm",
            "synthetic_test",
            test_records,
            test_scores,
            threshold,
            seed=seed,
            bootstrap_samples=bootstrap_samples,
        )
    )
    metrics.extend(
        _evaluation_rows(
            "patch-lightgbm",
            "real_capture_test",
            real_test_records,
            real_test_scores,
            threshold,
            seed=seed + 1,
            bootstrap_samples=bootstrap_samples,
        )
    )
    metrics.extend(
        _evaluation_rows(
            "patch-lightgbm",
            "midv2020_photos_scans",
            midv_records,
            midv_scores,
            threshold,
            seed=seed + 2,
            bootstrap_samples=bootstrap_samples,
        )
    )
    metrics.append(
        _domain_gap_row(
            "patch-lightgbm",
            test_records,
            test_scores,
            real_test_records,
            real_test_scores,
            seed=seed + 3,
            bootstrap_samples=bootstrap_samples,
        )
    )
    bundle = None
    if retain_bundle:
        bundle = {
            "booster": booster,
            "model_version": model_version,
            "threshold": threshold,
            "train_head_features": all_head_features,
            "train_head_records": all_head_records,
            "validation_head_features": validation_head_features,
            "validation_records": validation_records,
            "test_head_features": test_head_features,
            "test_records": test_records,
            "real_train_head_features": real_train_head_features,
            "real_train_records": real_train_records,
            "real_test_head_features": real_test_head_features,
            "real_test_records": real_test_records,
            "midv_head_features": midv_head_features,
            "midv_records": midv_records,
            "midv_scores": midv_scores,
            "test_scores": test_scores,
            "real_test_scores": real_test_scores,
            "seed": seed,
        }
    gap = metrics[-1]
    synthetic_overall = next(
        row
        for row in metrics
        if row["evaluation_set"] == "synthetic_test" and row["breakdown"] == "overall"
    )
    real_overall = next(
        row
        for row in metrics
        if row["evaluation_set"] == "real_capture_test" and row["breakdown"] == "overall"
    )
    augmentation_row = {
        "variant": variant,
        "augmentations": ";".join(sorted(augmentation_set)) or "none",
        "model": "patch-lightgbm",
        "model_version": model_version,
        "train_seed": seed,
        "bootstrap_unit": "physical_card",
        "n_train_synthetic_cards": len(set(train_seeds)),
        "n_synthetic_test_cards": gap["n_synthetic_cards"],
        "n_synthetic_test_images": gap["n_synthetic_images"],
        "n_real_capture_test_cards": gap["n_real_capture_cards"],
        "n_real_capture_test_images": gap["n_real_capture_images"],
        "synthetic_auroc": gap["synthetic_auroc"],
        "synthetic_auroc_ci_low": synthetic_overall["auroc_ci_low"],
        "synthetic_auroc_ci_high": synthetic_overall["auroc_ci_high"],
        "real_capture_auroc": gap["real_capture_auroc"],
        "real_capture_auroc_ci_low": real_overall["auroc_ci_low"],
        "real_capture_auroc_ci_high": real_overall["auroc_ci_high"],
        "real_capture_tpr_at_5pct_fpr": real_overall["tpr_at_5pct_fpr"],
        "real_capture_tpr_ci_low": real_overall["tpr_at_5pct_fpr_ci_low"],
        "real_capture_tpr_ci_high": real_overall["tpr_at_5pct_fpr_ci_high"],
        "real_capture_fpr_at_operating_threshold": real_overall["fpr_at_operating_threshold"],
        "real_capture_fpr_ci_low": real_overall["fpr_at_operating_threshold_ci_low"],
        "real_capture_fpr_ci_high": real_overall["fpr_at_operating_threshold_ci_high"],
        "gap_auroc": gap["synthetic_minus_real_auroc"],
        "gap_ci_low": gap["gap_ci_low"],
        "gap_ci_high": gap["gap_ci_high"],
        "gap_bootstrap_valid": gap["bootstrap_valid"],
        "operating_threshold": threshold,
        "threshold_source": "synthetic_validation_genuine_cards",
    }
    return metrics, [augmentation_row], bundle, model_version


def _fewshot_rows(
    bundle: dict[str, Any],
    *,
    fewshot_k_values: Sequence[int],
    repeats: int,
    seed: int,
    bootstrap_samples: int,
) -> list[dict[str, Any]]:
    train_records = bundle["train_head_records"]
    train_features = bundle["train_head_features"]
    validation_records = bundle["validation_records"]
    validation_features = bundle["validation_head_features"]
    test_records = bundle["test_records"]
    test_features = bundle["test_head_features"]
    real_training_records = bundle["real_train_records"]
    real_training_features = bundle["real_train_head_features"]
    real_test_records = bundle["real_test_records"]
    real_test_features = bundle["real_test_head_features"]
    unique_pool = sorted({record.group_id for record in real_training_records})
    max_k = max(fewshot_k_values, default=0)
    if max_k > len(unique_pool):
        raise ValueError(
            f"few-shot k={max_k} requires that many held-out real training card groups; "
            f"only {len(unique_pool)} are available"
        )
    rows: list[dict[str, Any]] = []
    for k in fewshot_k_values:
        if k < 0:
            raise ValueError("few-shot k values must be non-negative")
        for draw in range(repeats):
            rng = np.random.default_rng(seed + k * 1009 + draw)
            selected_groups = set(rng.choice(unique_pool, size=k, replace=False)) if k else set()
            selected_indexes = [
                index
                for index, record in enumerate(real_training_records)
                if record.group_id in selected_groups
            ]
            selected_records = [real_training_records[index] for index in selected_indexes]
            head_features = np.concatenate(
                (train_features, real_training_features[selected_indexes]), axis=0
            )
            head_records = [*train_records, *selected_records]
            head = _fit_score_head(head_features, head_records, seed=seed + draw + k)
            validation_scores = _score(head, validation_features)
            threshold = select_validation_threshold(validation_records, validation_scores)
            test_scores = _score(head, test_features)
            real_scores = _score(head, real_test_features)
            synthetic_row = _metric_values_with_ci(
                "patch-lightgbm",
                "synthetic_test",
                test_records,
                test_scores,
                threshold,
                seed=seed + draw + k * 10,
                bootstrap_samples=bootstrap_samples,
            )
            real_row = _metric_values_with_ci(
                "patch-lightgbm",
                "real_capture_test",
                real_test_records,
                real_scores,
                threshold,
                seed=seed + draw + k * 10 + 1,
                bootstrap_samples=bootstrap_samples,
            )
            gap, gap_low, gap_high, gap_valid = _gap_estimate(
                test_records,
                test_scores,
                real_test_records,
                real_scores,
                seed=seed + draw + k * 10 + 2,
                bootstrap_samples=bootstrap_samples,
            )
            rows.append(
                {
                    "model": "patch-lightgbm-score-head-refit",
                    "experiment_seed": seed,
                    "draw_seed": seed + k * 1009 + draw,
                    "k_real_cards": k,
                    "draw": draw,
                    "selected_real_card_ids": ";".join(sorted(selected_groups)),
                    "n_selected_real_cards": len(selected_groups),
                    "n_synthetic_test_cards": synthetic_row["n_cards"],
                    "n_synthetic_test_images": synthetic_row["n_images"],
                    "n_real_capture_test_cards": real_row["n_cards"],
                    "n_real_capture_test_images": real_row["n_images"],
                    "synthetic_auroc": synthetic_row["auroc"],
                    "synthetic_auroc_ci_low": synthetic_row["auroc_ci_low"],
                    "synthetic_auroc_ci_high": synthetic_row["auroc_ci_high"],
                    "synthetic_tpr_at_5pct_fpr": synthetic_row["tpr_at_5pct_fpr"],
                    "synthetic_tpr_ci_low": synthetic_row["tpr_at_5pct_fpr_ci_low"],
                    "synthetic_tpr_ci_high": synthetic_row["tpr_at_5pct_fpr_ci_high"],
                    "synthetic_fpr_at_operating_threshold": synthetic_row[
                        "fpr_at_operating_threshold"
                    ],
                    "synthetic_fpr_ci_low": synthetic_row["fpr_at_operating_threshold_ci_low"],
                    "synthetic_fpr_ci_high": synthetic_row["fpr_at_operating_threshold_ci_high"],
                    "real_capture_auroc": real_row["auroc"],
                    "real_capture_auroc_ci_low": real_row["auroc_ci_low"],
                    "real_capture_auroc_ci_high": real_row["auroc_ci_high"],
                    "real_capture_tpr_at_5pct_fpr": real_row["tpr_at_5pct_fpr"],
                    "real_capture_tpr_ci_low": real_row["tpr_at_5pct_fpr_ci_low"],
                    "real_capture_tpr_ci_high": real_row["tpr_at_5pct_fpr_ci_high"],
                    "real_capture_fpr_at_operating_threshold": real_row[
                        "fpr_at_operating_threshold"
                    ],
                    "real_capture_fpr_ci_low": real_row["fpr_at_operating_threshold_ci_low"],
                    "real_capture_fpr_ci_high": real_row["fpr_at_operating_threshold_ci_high"],
                    "gap_auroc": gap,
                    "gap_ci_low": gap_low,
                    "gap_ci_high": gap_high,
                    "gap_bootstrap_valid": gap_valid,
                    "small_gap_max_abs": SMALL_GAP_LIMIT,
                    "large_gap_min_abs": LARGE_GAP_LIMIT,
                    "operating_threshold": threshold,
                    "threshold_source": "synthetic_validation_genuine_cards",
                    "bootstrap_unit": "physical_card",
                }
            )
    return rows


def _vision_training_records(
    examples: Sequence[ImageExample],
    extra_records: Sequence[ManifestRecord],
    directory: Path,
) -> list[ManifestRecord]:
    records = []
    for index, example in enumerate(examples):
        image_path = directory / f"synthetic_{index}.npy"
        np.save(image_path, example.image)
        records.append(
            ManifestRecord(
                path=str(image_path),
                doc_type=example.record.doc_type,
                label=example.record.label,
                attack_type=example.record.attack_type,
                source="synthetic",
                group_id=example.record.group_id,
                condition=example.record.condition,
                seed=example.record.seed,
            )
        )
    records.extend(extra_records)
    return records


def _run_cnn_baselines(
    *,
    train_seeds: Sequence[int],
    test_seeds: Sequence[int],
    validation_records: Sequence[ManifestRecord],
    real_test: Sequence[ImageExample],
    midv: Sequence[ImageExample],
    idnet_records: Sequence[ManifestRecord],
    seed: int,
    bootstrap_samples: int,
    epochs: int,
    include_cnn: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    if not include_cnn:
        return [], [], "disabled by caller"
    try:
        import torch

        from docscreen.baselines.vision import MobileNetClassifier, ResNetClassifier
    except (ImportError, RuntimeError) as error:
        return [], [], f"not run: {error}"

    train_examples = _synthetic_examples(train_seeds, AUGMENTATIONS)
    test_examples = _synthetic_examples(test_seeds, AUGMENTATIONS)
    validation_examples = _synthetic_examples(
        [int(record.seed) for record in validation_records[:: len(ATTACKS) + 1]],
        AUGMENTATIONS,
    )
    validation_records = [example.record for example in validation_examples]
    validation_images = [example.image for example in validation_examples]
    test_records = [example.record for example in test_examples]
    real_records = [example.record for example in real_test]
    midv_records = [example.record for example in midv]
    metrics: list[dict[str, Any]] = []
    models: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="docscreen-rq2-") as temp_dir:
        training_records = _vision_training_records(
            train_examples,
            idnet_records,
            Path(temp_dir),
        )
        for model_name, model_type in (
            ("resnet50", ResNetClassifier),
            ("mobilenet_v2", MobileNetClassifier),
        ):
            model_seed = seed + (0 if model_name == "resnet50" else 1)
            model = model_type(
                image_size=64,
                epochs=epochs,
                batch_size=8,
                seed=model_seed,
                device="cpu",
            )
            model.fit(training_records)
            validation_scores = model.predict_proba(validation_images).reshape(-1)
            threshold = select_validation_threshold(validation_records, validation_scores)
            test_scores = model.predict_proba([item.image for item in test_examples]).reshape(-1)
            real_scores = model.predict_proba([item.image for item in real_test]).reshape(-1)
            midv_scores = model.predict_proba([item.image for item in midv]).reshape(-1)
            metrics.extend(
                _evaluation_rows(
                    f"cnn-{model_name}",
                    "synthetic_test",
                    test_records,
                    test_scores,
                    threshold,
                    seed=model_seed,
                    bootstrap_samples=bootstrap_samples,
                )
            )
            metrics.extend(
                _evaluation_rows(
                    f"cnn-{model_name}",
                    "real_capture_test",
                    real_records,
                    real_scores,
                    threshold,
                    seed=model_seed + 1,
                    bootstrap_samples=bootstrap_samples,
                )
            )
            metrics.extend(
                _evaluation_rows(
                    f"cnn-{model_name}",
                    "midv2020_photos_scans",
                    midv_records,
                    midv_scores,
                    threshold,
                    seed=model_seed + 2,
                    bootstrap_samples=bootstrap_samples,
                )
            )
            metrics.append(
                _domain_gap_row(
                    f"cnn-{model_name}",
                    test_records,
                    test_scores,
                    real_records,
                    real_scores,
                    seed=model_seed + 3,
                    bootstrap_samples=bootstrap_samples,
                )
            )
            models.append(
                {
                    "model": f"cnn-{model_name}",
                    "model_version": str(torch.__version__),
                    "train_seed": model_seed,
                    "training_sources": "synthetic" + (";idnet" if idnet_records else ""),
                    "evaluation_sources": (
                        "self-captured printed mock cards; MIDV-2020 genuine-only"
                    ),
                    "status": "completed",
                    "weights": "random initialization; no downloads",
                }
            )
    return metrics, models, "completed"


def run_synthetic_to_real(
    real_capture_manifest: str | Path,
    midv_root: str | Path,
    *,
    output_dir: str | Path = DEFAULT_RESULTS,
    confirm_mock_captures: bool = False,
    accept_midv_license: bool = False,
    idnet_locations: Sequence[str | Path] | None = None,
    idnet_max_per_class: int = 100,
    seed: int = 42,
    train_cards: int = 120,
    validation_cards: int = 32,
    test_cards: int = 48,
    real_test_fraction: float = 0.5,
    bootstrap_samples: int = BOOTSTRAP_SAMPLES,
    fewshot_k_values: Sequence[int] = (0, 5, 10, 20),
    fewshot_repeats: int = 5,
    lightgbm_rounds: int = 180,
    cnn_epochs: int = 1,
    include_cnn: bool = True,
) -> Path:
    """Train and evaluate the RQ2 models on local data, writing result artifacts."""
    manifest_path = Path(real_capture_manifest)
    midv_path = Path(midv_root)
    output = Path(output_dir)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"real-capture manifest does not exist: {manifest_path}")
    if not midv_path.is_dir():
        raise FileNotFoundError(f"MIDV-2020 folder does not exist: {midv_path}")
    if not confirm_mock_captures:
        raise ValueError(
            "confirm that real-capture rows contain only contributor-printed mock cards"
        )
    if not accept_midv_license:
        raise ValueError("MIDV-2020 licence acceptance is required; pass accept_midv_license=True")
    if min(train_cards, validation_cards, test_cards, bootstrap_samples, fewshot_repeats) < 1:
        raise ValueError("card counts, bootstrap_samples, and fewshot_repeats must be positive")
    if lightgbm_rounds < 2:
        raise ValueError("lightgbm_rounds must be at least two")
    if idnet_max_per_class < 1:
        raise ValueError("idnet_max_per_class must be positive")
    if not fewshot_k_values or any(k < 0 for k in fewshot_k_values):
        raise ValueError("fewshot_k_values must contain non-negative integers")

    all_capture_records = [
        record
        for record in read_manifest(manifest_path)
        if record.source == "real"
        and record.location.lower() != "midv2020"
        and not record.group_id.lower().startswith("midv2020-")
    ]
    if not all_capture_records:
        raise ValueError("manifest contains no real printed-mock-card capture rows")
    if any(record.label not in {"genuine", "forged"} for record in all_capture_records):
        raise ValueError("real captures must have genuine or forged labels")
    real_train_records, real_test_records = _partition_real_groups(
        all_capture_records,
        seed=seed,
        test_fraction=real_test_fraction,
    )
    _assert_disjoint_groups(
        {
            "real_fewshot_pool": real_train_records,
            "real_test": real_test_records,
        }
    )
    real_pool_group_ids = {record.group_id for record in real_train_records}
    if max(fewshot_k_values) > len(real_pool_group_ids):
        raise ValueError(
            f"few-shot k={max(fewshot_k_values)} exceeds the available "
            f"{len(real_pool_group_ids)} real training card groups"
        )

    midv_records = MIDV2020Adapter().build(midv_path)
    real_train_examples = _load_local_examples(real_train_records, root=manifest_path.parent)
    real_test_examples = _load_local_examples(real_test_records, root=manifest_path.parent)
    midv_examples = _load_local_examples(midv_records)
    idnet_records: list[ManifestRecord] = []
    idnet_examples: list[PreparedImage] = []
    if idnet_locations:
        idnet_records = IDNetAdapter(max_images_per_class=idnet_max_per_class, seed=seed).build(
            list(idnet_locations), max_images_per_class=idnet_max_per_class, seed=seed
        )
        idnet_examples = _prepare_examples(_load_local_examples(idnet_records))

    train_seeds = list(range(seed, seed + train_cards))
    validation_start = seed + 1_000_000
    validation_seeds = list(range(validation_start, validation_start + validation_cards))
    test_start = seed + 2_000_000
    test_seeds = list(range(test_start, test_start + test_cards))
    train_groups = {f"synthetic-{item}" for item in train_seeds}
    validation_groups = {f"synthetic-{item}" for item in validation_seeds}
    test_groups = {f"synthetic-{item}" for item in test_seeds}
    if (
        train_groups & validation_groups
        or train_groups & test_groups
        or validation_groups & test_groups
    ):
        raise ValueError("synthetic train, validation, and test card groups overlap")
    named_group_records: dict[str, Sequence[ManifestRecord]] = {
        "synthetic_train": [
            ManifestRecord("", "other", "genuine", "none", "synthetic", group_id=g)
            for g in train_groups
        ],
        "synthetic_validation": [
            ManifestRecord("", "other", "genuine", "none", "synthetic", group_id=g)
            for g in validation_groups
        ],
        "synthetic_test": [
            ManifestRecord("", "other", "genuine", "none", "synthetic", group_id=g)
            for g in test_groups
        ],
        "real_fewshot_pool": real_train_records,
        "real_test": real_test_records,
        "midv_test": midv_records,
    }
    if idnet_records:
        named_group_records["idnet_training"] = idnet_records
    _assert_disjoint_groups(named_group_records)

    real_train_prepared = _prepare_examples(real_train_examples)
    real_test_prepared = _prepare_examples(real_test_examples)
    midv_prepared = _prepare_examples(midv_examples)
    metrics_rows: list[dict[str, Any]] = []
    ablation_rows: list[dict[str, Any]] = []
    model_rows: list[dict[str, Any]] = []
    main_bundle: dict[str, Any] | None = None
    main_version = ""

    profiles: list[tuple[str, set[str]]] = [
        ("all", set(AUGMENTATIONS)),
        ("none", set()),
        *[
            (f"without_{augmentation}", set(AUGMENTATIONS) - {augmentation})
            for augmentation in AUGMENTATIONS
        ],
    ]
    for index, (variant, augmentation_set) in enumerate(profiles):
        variant_seed = seed + index * 101
        model_metrics, model_ablation, bundle, model_version = _fit_variant(
            variant,
            augmentation_set,
            train_seeds,
            validation_seeds,
            test_seeds,
            idnet_examples,
            real_train_prepared,
            real_test_prepared,
            midv_prepared,
            seed=variant_seed,
            bootstrap_samples=bootstrap_samples,
            rounds=lightgbm_rounds,
            retain_bundle=variant == "all",
        )
        ablation_rows.extend(model_ablation)
        if variant == "all":
            metrics_rows.extend(model_metrics)
            main_bundle = bundle
            main_version = model_version
        elif variant == "none":
            ablation_rows[-1]["variant"] = "none"
        del model_metrics, bundle
    if main_bundle is None:
        raise RuntimeError("full-augmentation model bundle was not produced")

    fewshot_rows = _fewshot_rows(
        main_bundle,
        fewshot_k_values=fewshot_k_values,
        repeats=fewshot_repeats,
        seed=seed,
        bootstrap_samples=bootstrap_samples,
    )
    cnn_metrics, cnn_model_rows, cnn_status = _run_cnn_baselines(
        train_seeds=train_seeds,
        test_seeds=test_seeds,
        validation_records=main_bundle["validation_records"],
        real_test=real_test_examples,
        midv=midv_examples,
        idnet_records=idnet_records,
        seed=seed + 7000,
        bootstrap_samples=bootstrap_samples,
        epochs=cnn_epochs,
        include_cnn=include_cnn,
    )
    metrics_rows.extend(cnn_metrics)

    model_rows.append(
        {
            "model": "patch-lightgbm",
            "model_version": main_version,
            "train_seed": seed,
            "training_sources": "synthetic" + (";idnet" if idnet_records else ""),
            "evaluation_sources": ("self-captured printed mock cards; MIDV-2020 genuine-only"),
            "status": "completed",
            "weights": "trained locally; no downloads",
        }
    )
    model_rows.append(
        {
            "model": "logistic-regression-image-score-head",
            "model_version": version("scikit-learn"),
            "train_seed": seed,
            "training_sources": "synthetic" + (";idnet" if idnet_records else ""),
            "evaluation_sources": ("self-captured printed mock cards; MIDV-2020 genuine-only"),
            "status": "completed; few-shot refit uses selected physical-card groups",
            "weights": "CPU; fitted locally",
        }
    )
    if include_cnn and cnn_status.startswith("not run:"):
        model_rows.extend(
            [
                {
                    "model": "cnn-resnet50",
                    "model_version": "",
                    "train_seed": seed + 7000,
                    "training_sources": "synthetic" + (";idnet" if idnet_records else ""),
                    "evaluation_sources": (
                        "self-captured printed mock cards; MIDV-2020 genuine-only"
                    ),
                    "status": cnn_status,
                    "weights": "random initialization; no downloads",
                },
                {
                    "model": "cnn-mobilenet_v2",
                    "model_version": "",
                    "train_seed": seed + 7001,
                    "training_sources": "synthetic" + (";idnet" if idnet_records else ""),
                    "evaluation_sources": (
                        "self-captured printed mock cards; MIDV-2020 genuine-only"
                    ),
                    "status": cnn_status,
                    "weights": "random initialization; no downloads",
                },
            ]
        )
    model_rows.extend(cnn_model_rows)
    model_rows.append(
        {
            "model": "experiment",
            "model_version": "synthetic-to-real-v1",
            "train_seed": seed,
            "training_sources": f"synthetic;real_fewshot_pool_cards={len(real_pool_group_ids)}",
            "evaluation_sources": "self-captured printed mock cards; MIDV-2020 genuine-only",
            "status": f"completed;cnn={cnn_status}",
            "weights": "thresholds selected on synthetic validation only",
        }
    )

    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "synthetic_real_domain_metrics.csv", metrics_rows)
    _write_csv(output / "synthetic_real_domain_fewshot.csv", fewshot_rows)
    _write_csv(output / "synthetic_real_domain_augmentation_ablation.csv", ablation_rows)
    _write_csv(output / "synthetic_real_domain_models.csv", model_rows)
    _write_gap_plot(fewshot_rows, output / "synthetic_real_domain_fewshot_gap.svg")
    _write_summary(output, completed=True)
    return output


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point for the local RQ2 experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-capture-manifest", default=str(DEFAULT_CAPTURE_MANIFEST))
    parser.add_argument("--midv-root", default=str(DEFAULT_MIDV_ROOT))
    parser.add_argument("--confirm-mock-captures", action="store_true")
    parser.add_argument("--accept-midv-license", action="store_true")
    parser.add_argument("--idnet-location", nargs="+")
    parser.add_argument("--idnet-max-per-class", type=int, default=100)
    parser.add_argument("--output-dir", default=str(DEFAULT_RESULTS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-cards", type=int, default=120)
    parser.add_argument("--validation-cards", type=int, default=32)
    parser.add_argument("--test-cards", type=int, default=48)
    parser.add_argument("--real-test-fraction", type=float, default=0.5)
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    parser.add_argument("--fewshot-k-values", type=int, nargs="+", default=[0, 5, 10, 20])
    parser.add_argument("--fewshot-repeats", type=int, default=5)
    parser.add_argument("--lightgbm-rounds", type=int, default=180)
    parser.add_argument("--cnn-epochs", type=int, default=1)
    parser.add_argument("--no-cnn", action="store_true")
    args = parser.parse_args(argv)
    manifest = Path(args.real_capture_manifest)
    midv = Path(args.midv_root)
    missing = []
    if not manifest.is_file():
        missing.append(f"real-capture manifest missing: {manifest}")
    if not midv.is_dir():
        missing.append(f"MIDV-2020 local folder missing: {midv}")
    if not args.confirm_mock_captures:
        missing.append("mock-capture confirmation missing; pass --confirm-mock-captures")
    if not args.accept_midv_license:
        missing.append("MIDV-2020 licence acceptance missing; pass --accept-midv-license")
    if missing:
        _write_not_yet_run_summary(Path(args.output_dir), missing)
        print(f"not yet run; see {Path(args.output_dir) / 'summary.md'}")
        return
    try:
        run_synthetic_to_real(
            manifest,
            midv,
            output_dir=args.output_dir,
            confirm_mock_captures=args.confirm_mock_captures,
            accept_midv_license=args.accept_midv_license,
            idnet_locations=args.idnet_location,
            idnet_max_per_class=args.idnet_max_per_class,
            seed=args.seed,
            train_cards=args.train_cards,
            validation_cards=args.validation_cards,
            test_cards=args.test_cards,
            real_test_fraction=args.real_test_fraction,
            bootstrap_samples=args.bootstrap_samples,
            fewshot_k_values=args.fewshot_k_values,
            fewshot_repeats=args.fewshot_repeats,
            lightgbm_rounds=args.lightgbm_rounds,
            cnn_epochs=args.cnn_epochs,
            include_cnn=not args.no_cnn,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        _write_not_yet_run_summary(Path(args.output_dir), [str(error)])
        print(f"not yet run; see {Path(args.output_dir) / 'summary.md'}")
        raise
    print(f"completed; results saved to {Path(args.output_dir)}")


if __name__ == "__main__":
    main()
