"""Evaluate synthetic-only generative-edit detection and localization."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from docscreen.data.degrade.simulators import jpeg_recompression, printed_rephotographed
from docscreen.data.loaders import _read_image
from docscreen.data.manifest import ManifestRecord
from docscreen.data.synthetic_dataset import ATTACKS, build_sample
from docscreen.data.synthetic_docs import DOC_TYPES
from docscreen.explain.metrics import intersection_over_union, pixel_auroc, pointing_game
from docscreen.forensics.patch_model import extract_features, grid_labels

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "data" / "ai_edits" / "manifest.csv"
DEFAULT_RESULTS = ROOT / "results" / "ai_edit_detection"
TARGET_FPR = 0.05
POSITIVE_PATCH_FRACTION = 0.25
PATCHES_PER_CLASS_PER_IMAGE = 192
GENERATOR_MODELS = {
    "A": {
        "model_id": "stable-diffusion-v1-5/stable-diffusion-inpainting",
        "revision": "8a4288a76071f7280aedbdb3253bdb9e9d5d84bb",
        "license": "CreativeML Open RAIL-M",
    },
    "B": {
        "model_id": "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
        "revision": "115134f363124c53c7d878647567d04daf26e41e",
        "license": "OpenRAIL++",
    },
}
CLASSICAL_ATTACKS = ATTACKS


@dataclass(frozen=True)
class EditExample:
    """Image and provenance metadata from one synthetic source document."""

    record: ManifestRecord
    image: np.ndarray
    mask: np.ndarray
    generator_id: str
    edit_region: str
    prompt: str


@dataclass(frozen=True)
class PreparedExample:
    """Patch features and labels for one image."""

    example: EditExample
    features: np.ndarray
    grid_shape: tuple[int, int]
    work_shape: tuple[int, int]


def _read_manifest(path: Path) -> list[EditExample]:
    provenance_path = path.parent / "generator_provenance.json"
    if not provenance_path.is_file():
        raise ValueError(f"generator provenance is required: {provenance_path}")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if provenance.get("data_source") != (
        "procedural synthetic documents only; no real identity documents"
    ):
        raise ValueError("AI-edit data provenance does not confirm procedural synthetic sources")
    required = {
        "path",
        "mask_path",
        "doc_type",
        "label",
        "attack_type",
        "group_id",
        "seed",
        "generator_id",
        "edit_region",
        "prompt",
        "model_id",
        "model_revision",
        "model_license",
    }
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"AI-edit manifest is missing columns: {', '.join(sorted(missing))}")
        examples = []
        for line, row in enumerate(reader, start=2):
            if row.get("source", "").strip() != "synthetic":
                raise ValueError(f"row {line}: AI-edit data must be marked synthetic")
            generator_id = row["generator_id"].strip()
            if generator_id not in GENERATOR_MODELS:
                raise ValueError(f"row {line}: unsupported generator_id {generator_id!r}")
            model = GENERATOR_MODELS[generator_id]
            for field, expected in (
                ("model_id", model["model_id"]),
                ("model_revision", model["revision"]),
                ("model_license", model["license"]),
            ):
                if row[field].strip() != expected:
                    raise ValueError(
                        f"row {line}: {field} does not match the pinned generator {generator_id}"
                    )
            image_path = Path(row["path"])
            mask_path = Path(row["mask_path"])
            image_path = image_path if image_path.is_absolute() else path.parent / image_path
            mask_path = mask_path if mask_path.is_absolute() else path.parent / mask_path
            for candidate in (image_path, mask_path):
                try:
                    candidate.resolve().relative_to(path.parent.resolve())
                except ValueError as error:
                    raise ValueError(
                        f"row {line}: image and mask paths must stay inside "
                        "the generated data folder"
                    ) from error
            image = _read_image(image_path)
            if image.ndim == 2:
                image = np.repeat(image[..., None], 3, axis=2)
            image = np.asarray(image[:, :, :3], dtype=np.uint8)
            mask = _read_image(mask_path)
            if mask.ndim == 3:
                mask = cv2.cvtColor(mask[:, :, :3], cv2.COLOR_RGB2GRAY)
            mask = cv2.resize(
                (np.asarray(mask) > 0).astype(np.uint8),
                (image.shape[1], image.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            record = ManifestRecord(
                path=str(image_path),
                doc_type=row["doc_type"].strip(),
                label=row["label"].strip(),
                attack_type=row["attack_type"].strip(),
                source="synthetic",
                mask_path=str(mask_path),
                group_id=row["group_id"].strip(),
                seed=row["seed"].strip(),
            )
            if not record.group_id or not record.seed:
                raise ValueError(f"row {line}: source group and seed are required")
            if record.label == "genuine":
                if record.attack_type != "none" or mask.any():
                    raise ValueError(
                        f"row {line}: genuine rows must have an empty mask and no attack"
                    )
            elif record.label != "forged" or record.attack_type != "ai_edit" or not mask.any():
                raise ValueError(f"row {line}: forged rows must be masked ai_edit examples")
            edit_region = row["edit_region"].strip()
            prompt = row["prompt"].strip()
            if record.label == "forged" and (
                edit_region not in {"portrait", "background", "seal", "ghost_image"}
                or not prompt
            ):
                raise ValueError(f"row {line}: generated edit region and prompt are required")
            if record.doc_type == "other" or record.attack_type not in {"none", "ai_edit"}:
                raise ValueError(f"row {line}: AI-edit manifest contains an unsupported class")
            examples.append(
                EditExample(
                    record,
                    image,
                    mask,
                    generator_id,
                    edit_region,
                    prompt,
                )
            )
    _validate_examples(examples)
    return examples


def _validate_examples(examples: Sequence[EditExample]) -> None:
    if not examples:
        raise ValueError("AI-edit manifest contains no examples")
    groups: dict[str, list[EditExample]] = defaultdict(list)
    group_generators: dict[str, str] = {}
    generator_groups: dict[str, set[str]] = defaultdict(set)
    for example in examples:
        group = example.record.group_id
        previous = group_generators.setdefault(group, example.generator_id)
        if previous != example.generator_id:
            raise ValueError(f"source-document group crosses generator sets: {group}")
        generator_groups[example.generator_id].add(group)
        groups[group].append(example)
    overlap = generator_groups["A"] & generator_groups["B"]
    if overlap:
        raise ValueError(f"generator A/B source-document leakage: {sorted(overlap)[:5]}")
    for generator in ("A", "B"):
        if len(generator_groups[generator]) < 3:
            raise ValueError(f"generator {generator} needs at least three source-document groups")
    for group, rows in groups.items():
        labels = {row.record.label for row in rows}
        if labels != {"genuine", "forged"}:
            raise ValueError(f"source-document group {group} must include genuine and forged rows")
        if len({row.record.doc_type for row in rows}) != 1:
            raise ValueError(f"source-document group {group} has inconsistent document types")
        regions = {row.edit_region for row in rows if row.record.label == "forged"}
        if regions != {"portrait", "background", "seal", "ghost_image"}:
            raise ValueError(f"source-document group {group} is missing one or more edit regions")


def _split_groups(
    examples: Sequence[EditExample], *, seed: int
) -> tuple[set[str], set[str], set[str]]:
    group_ids = sorted(
        {item.record.group_id for item in examples if item.generator_id == "A"}
    )
    if len(group_ids) < 3:
        raise ValueError(
            "generator A needs at least three source documents for train/validation/test"
        )
    random.Random(seed).shuffle(group_ids)
    test_count = max(1, round(len(group_ids) * 0.2))
    validation_count = max(1, round(len(group_ids) * 0.2))
    if test_count + validation_count >= len(group_ids):
        test_count = validation_count = 1
    test = set(group_ids[:test_count])
    validation = set(group_ids[test_count : test_count + validation_count])
    train = set(group_ids[test_count + validation_count :])
    if not train:
        raise ValueError("generator A split leaves no training source documents")
    if train & validation or train & test or validation & test:
        raise ValueError("source-document leakage in generator A split")
    return train, validation, test


def _select(examples: Sequence[EditExample], groups: set[str]) -> list[EditExample]:
    return [item for item in examples if item.record.group_id in groups]


def _classical_examples(seed: int, cards: int) -> list[EditExample]:
    examples = []
    for index in range(cards):
        document_seed = seed + index
        doc_type = DOC_TYPES[document_seed % len(DOC_TYPES)]
        for attack in (None, *CLASSICAL_ATTACKS):
            sample = build_sample(document_seed, attack, doc_type=doc_type)
            attack_name = attack or "none"
            examples.append(
                EditExample(
                    ManifestRecord(
                        path=f"classical-{document_seed}-{attack_name}",
                        doc_type=doc_type,
                        label="genuine" if attack is None else "forged",
                        attack_type=attack_name,
                        source="synthetic",
                        group_id=f"classical-{document_seed}",
                        seed=str(document_seed),
                    ),
                    sample.image,
                    sample.mask,
                    "classical",
                    attack_name,
                    "",
                )
            )
    return examples


def _prepare(examples: Sequence[EditExample]) -> list[PreparedExample]:
    prepared = []
    for example in examples:
        features, grid, work_shape = extract_features(example.image)
        if features.size == 0:
            raise ValueError(f"image is too small for patch analysis: {example.record.path}")
        prepared.append(PreparedExample(example, features, grid, work_shape))
    return prepared


def _fit_detector(
    examples: Sequence[PreparedExample], *, seed: int, trees: int
) -> Any:
    try:
        from sklearn.ensemble import RandomForestClassifier
    except ImportError as error:
        raise RuntimeError("scikit-learn is required; install the project 'ml' extra") from error
    rng = np.random.default_rng(seed)
    feature_rows = []
    label_rows = []
    for item in examples:
        fractions = grid_labels(item.example.mask, item.work_shape)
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
        feature_rows.append(item.features[selected])
        label_rows.append(
            np.r_[np.ones(len(positive), dtype=np.uint8), np.zeros(len(negative), dtype=np.uint8)]
        )
    if not feature_rows:
        raise ValueError("no labeled patches were available")
    x = np.concatenate(feature_rows)
    y = np.concatenate(label_rows)
    if np.unique(y).size != 2:
        raise ValueError("patch training requires both manipulated and unedited patches")
    detector = RandomForestClassifier(
        n_estimators=trees,
        max_depth=14,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=1,
    )
    detector.fit(x, y)
    return detector


def _predict(
    detector: Any, examples: Sequence[PreparedExample]
) -> tuple[np.ndarray, list[np.ndarray]]:
    scores = []
    heatmaps = []
    for item in examples:
        grid = detector.predict_proba(item.features)[:, 1].reshape(item.grid_shape)
        height, width = item.example.image.shape[:2]
        heat = cv2.resize(grid, (width, height), interpolation=cv2.INTER_CUBIC)
        heat = np.clip(heat, 0.0, 1.0).astype(np.float32)
        flat = np.sort(heat.ravel())[::-1]
        top = max(1, int(math.ceil(flat.size * 0.01)))
        scores.append(float(flat[:top].mean()))
        heatmaps.append(heat)
    return np.asarray(scores, dtype=np.float64), heatmaps


def _threshold(records: Sequence[ManifestRecord], scores: Sequence[float]) -> float:
    genuine = np.asarray(
        [score for record, score in zip(records, scores, strict=True) if record.label == "genuine"]
    )
    if not len(genuine):
        raise ValueError("validation threshold requires genuine source documents")
    for threshold in np.sort(np.unique(genuine)):
        if np.mean(genuine >= threshold) <= TARGET_FPR:
            return float(threshold)
    return float(np.nextafter(genuine.max(), np.inf))


def _auc(targets: np.ndarray, scores: np.ndarray) -> float:
    positive = scores[targets]
    negative = scores[~targets]
    if not len(positive) or not len(negative):
        return float("nan")
    comparisons = (positive[:, None] > negative[None, :]).sum()
    ties = (positive[:, None] == negative[None, :]).sum()
    return float((comparisons + 0.5 * ties) / (len(positive) * len(negative)))


def _metric_values(
    records: Sequence[ManifestRecord],
    scores: np.ndarray,
    heatmaps: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
    threshold: float,
) -> dict[str, float]:
    targets = np.asarray([record.label == "forged" for record in records], dtype=bool)
    predicted = scores >= threshold
    positive_count = int(targets.sum())
    negative_count = int((~targets).sum())
    forged_indexes = [index for index, record in enumerate(records) if record.label == "forged"]
    spatial = [
        (
            pixel_auroc(heatmaps[index], masks[index]),
            float(pointing_game(heatmaps[index], masks[index])),
            intersection_over_union(
                heatmaps[index], masks[index], threshold=0.5
            ),
        )
        for index in forged_indexes
    ]
    return {
        "auroc": _auc(targets, scores),
        "tpr_at_5pct_fpr": (
            float(np.logical_and(targets, predicted).sum() / positive_count)
            if positive_count
            else float("nan")
        ),
        "fpr_at_operating_threshold": (
            float(np.logical_and(~targets, predicted).sum() / negative_count)
            if negative_count
            else float("nan")
        ),
        "pixel_auroc": float(np.mean([value[0] for value in spatial])) if spatial else float("nan"),
        "pointing_game": (
            float(np.mean([value[1] for value in spatial]))
            if spatial
            else float("nan")
        ),
        "iou_at_0_5": float(np.mean([value[2] for value in spatial])) if spatial else float("nan"),
    }


def _bootstrap_ci(
    records: Sequence[ManifestRecord],
    scores: np.ndarray,
    heatmaps: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
    threshold: float,
    metric: str,
    *,
    seed: int,
    samples: int,
) -> tuple[float, float, int]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        groups[record.group_id].append(index)
    group_ids = sorted(groups)
    rng = np.random.default_rng(seed)
    estimates = []
    if metric in {"pixel_auroc", "pointing_game", "iou_at_0_5"}:
        group_values = []
        metric_index = {
            "pixel_auroc": 0,
            "pointing_game": 1,
            "iou_at_0_5": 2,
        }[metric]
        for group_id in group_ids:
            values = []
            for index in groups[group_id]:
                if records[index].label != "forged":
                    continue
                if metric_index == 0:
                    value = pixel_auroc(heatmaps[index], masks[index])
                elif metric_index == 1:
                    value = float(pointing_game(heatmaps[index], masks[index]))
                else:
                    value = intersection_over_union(
                        heatmaps[index], masks[index], threshold=0.5
                    )
                values.append(value)
            if values:
                group_values.append(float(np.mean(values)))
        if not group_values:
            return float("nan"), float("nan"), 0
        group_values_array = np.asarray(group_values)
        for _ in range(samples):
            selected = rng.integers(0, len(group_values_array), size=len(group_values_array))
            estimates.append(float(group_values_array[selected].mean()))
        return (
            float(np.percentile(estimates, 2.5)),
            float(np.percentile(estimates, 97.5)),
            len(estimates),
        )
    for _ in range(samples):
        chosen = rng.choice(group_ids, size=len(group_ids), replace=True)
        indexes = [index for group_id in chosen for index in groups[str(group_id)]]
        targets = np.asarray(
            [records[index].label == "forged" for index in indexes], dtype=bool
        )
        predictions = scores[indexes] >= threshold
        if metric == "auroc":
            value = _auc(targets, scores[indexes])
        elif metric == "tpr_at_5pct_fpr":
            positives = int(targets.sum())
            value = (
                float(np.logical_and(targets, predictions).sum() / positives)
                if positives
                else float("nan")
            )
        else:
            negatives = int((~targets).sum())
            value = (
                float(np.logical_and(~targets, predictions).sum() / negatives)
                if negatives
                else float("nan")
            )
        if math.isfinite(value):
            estimates.append(value)
    if not estimates:
        return float("nan"), float("nan"), 0
    return (
        float(np.percentile(estimates, 2.5)),
        float(np.percentile(estimates, 97.5)),
        len(estimates),
    )


def _metric_row(
    model: str,
    protocol: str,
    evaluation_set: str,
    examples: Sequence[PreparedExample],
    scores: np.ndarray,
    heatmaps: Sequence[np.ndarray],
    threshold: float,
    *,
    seed: int,
    bootstrap_samples: int,
) -> dict[str, Any]:
    records = [item.example.record for item in examples]
    masks = [item.example.mask for item in examples]
    values = _metric_values(records, scores, heatmaps, masks, threshold)
    row: dict[str, Any] = {
        "model": model,
        "protocol": protocol,
        "evaluation_set": evaluation_set,
        "status": "completed",
        "threshold_source": "generator_A_validation_genuine_source_documents",
        "operating_threshold": threshold,
        "target_fpr": TARGET_FPR,
        "bootstrap_unit": "source_document",
        "bootstrap_seed": seed,
        "n_images": len(records),
        "n_source_documents": len({record.group_id for record in records}),
        "n_genuine_images": sum(record.label == "genuine" for record in records),
        "n_forged_images": sum(record.label == "forged" for record in records),
    }
    row.update(values)
    for metric in values:
        low, high, valid = _bootstrap_ci(
            records,
            scores,
            heatmaps,
            masks,
            threshold,
            metric,
            seed=seed + sum(ord(char) for char in metric),
            samples=bootstrap_samples,
        )
        row[f"{metric}_ci_low"] = low
        row[f"{metric}_ci_high"] = high
        row[f"{metric}_bootstrap_valid"] = valid
    return row


def _transformed(
    examples: Sequence[EditExample], condition: str, *, seed: int
) -> list[EditExample]:
    transformed = []
    for index, example in enumerate(examples):
        image = example.image.copy()
        mask = example.mask.copy()
        local_seed = seed + index
        if condition == "jpeg":
            bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            image = cv2.cvtColor(jpeg_recompression(bgr, severity=0.55), cv2.COLOR_BGR2RGB)
        elif condition == "resize":
            height, width = image.shape[:2]
            reduced = cv2.resize(
                image, (max(32, width // 2), max(32, height // 2)), interpolation=cv2.INTER_AREA
            )
            image = cv2.resize(reduced, (width, height), interpolation=cv2.INTER_CUBIC)
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        elif condition == "print_scan":
            image = printed_rephotographed(image, severity=0.55, seed=local_seed)
        elif condition == "jpeg_resize_print_scan":
            bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            image = cv2.cvtColor(jpeg_recompression(bgr, severity=0.55), cv2.COLOR_BGR2RGB)
            height, width = image.shape[:2]
            reduced = cv2.resize(
                image, (max(32, width // 2), max(32, height // 2)), interpolation=cv2.INTER_AREA
            )
            image = cv2.resize(reduced, (width, height), interpolation=cv2.INTER_CUBIC)
            image = printed_rephotographed(image, severity=0.55, seed=local_seed)
        else:
            raise ValueError(f"unknown robustness condition: {condition}")
        transformed.append(
            EditExample(
                example.record,
                image,
                mask,
                example.generator_id,
                example.edit_region,
                example.prompt,
            )
        )
    return transformed


def _verified_checkpoint(
    weight_path: str | Path | None,
    provenance_path: str | Path | None,
    *,
    license_accepted: bool,
) -> tuple[Path | None, str]:
    if not weight_path or not provenance_path:
        return None, "not run: local weights and provenance JSON are required"
    weights = Path(weight_path)
    metadata_path = Path(provenance_path)
    if not weights.is_file() or not metadata_path.is_file():
        return None, "not run: local weights or provenance JSON is missing"
    if not license_accepted:
        return None, "not run: the exact checkpoint licence has not been accepted"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    required = {"source", "version", "license", "sha256"}
    if not required.issubset(metadata):
        return None, "not run: provenance JSON must include source, version, license, sha256"
    if not all(
        isinstance(metadata[field], str) and metadata[field].strip()
        for field in ("source", "version", "license", "sha256")
    ):
        return None, "not run: provenance values must be non-empty strings"
    digest_builder = hashlib.sha256()
    with weights.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest_builder.update(chunk)
    if metadata["sha256"].lower() != digest_builder.hexdigest():
        return None, "not run: checkpoint SHA-256 does not match its provenance JSON"
    return weights, "verified local checkpoint"


def _zero_shot_predictions(
    module_name: str,
    weight_path: Path,
    repo_path: str | Path | None,
    examples: Sequence[PreparedExample],
) -> tuple[np.ndarray, list[np.ndarray]]:
    if module_name == "trufor":
        from docscreen.forensics.trufor_module import TruForModule

        module = TruForModule(weight_path, repo_path=repo_path, device="cpu")
    else:
        from docscreen.forensics.ngiml_module import NGIMLModule

        module = NGIMLModule(weight_path, repo_path=repo_path, device="cpu")
    scores = []
    heatmaps = []
    for item in examples:
        result = module.run(item.example.image, {})
        if not result.available or result.score is None or result.heatmap is None:
            raise RuntimeError(
                f"{module_name} inference unavailable for {item.example.record.path}"
            )
        heat = np.asarray(result.heatmap, dtype=np.float32)
        if heat.ndim != 2:
            heat = np.squeeze(heat)
        if heat.shape != item.example.mask.shape:
            heat = cv2.resize(
                heat,
                (item.example.mask.shape[1], item.example.mask.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        heatmaps.append(np.clip(heat, 0.0, 1.0))
        scores.append(float(np.clip(result.score, 0.0, 1.0)))
    return np.asarray(scores), heatmaps


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_summary(output: Path, rows: Sequence[dict[str, Any]], reason: str = "") -> None:
    output.mkdir(parents=True, exist_ok=True)
    lines = ["# Generative AI-edit detection", ""]
    if reason:
        lines += [
            "**Status: not yet run.** No evaluation metrics are available.",
            "",
            reason,
            "",
            "Generate local synthetic-only generator-A and held-out generator-B examples with "
            "`notebooks/generate_ai_edits.ipynb`, then run "
            "`python -m docscreen.experiments.ai_edit_detection`.",
            "",
        ]
    else:
        lines += [
            "**Status: results available.** Values below are read from "
            "`ai_edit_detection_metrics.csv`.",
            "",
            "Each interval resamples source-document groups, never individual images. "
            "The operating threshold is selected from genuine generator-A validation cards.",
            "",
            "| Protocol | Model | Evaluation set | AUROC (95% CI) | Source docs |",
            "|---|---|---|---|---:|",
        ]
        for row in rows:
            if row["evaluation_set"] not in {
                "generator_A_test",
                "generator_B_test",
                "generator_A_ai_edit_test",
                "generator_B_jpeg",
                "generator_B_resize",
                "generator_B_print_scan",
                "generator_B_jpeg_resize_print_scan",
            }:
                continue
            lines.append(
                f"| {row['protocol']} | {row['model']} | {row['evaluation_set']} | "
                f"{_format(row['auroc'])} ({_format(row['auroc_ci_low'])} to "
                f"{_format(row['auroc_ci_high'])}) | {row['n_source_documents']} |"
            )
        lines += [
            "",
            "TPR at the validation-selected 5% FPR threshold, held-out FPR, pixel AUROC, "
            "pointing game, IoU, their 95% source-document bootstrap intervals, and sample "
            "sizes are in the CSV. Classical OpenCV inpainting is `inpaint_classical`; "
            "generative edits are `ai_edit`.",
            "",
            "This experiment uses only procedural mock documents. It does not evaluate real "
            "people's identity documents. TruFor and NGIML are included only after local "
            "checkpoint hashes and licence acceptance are verified.",
            "",
        ]
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def _format(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "not estimable"
    return f"{number:.3f}" if math.isfinite(number) else "not estimable"


def run_ai_edit_detection(
    manifest_path: str | Path = DEFAULT_MANIFEST,
    *,
    output_dir: str | Path = DEFAULT_RESULTS,
    seed: int = 42,
    bootstrap_samples: int = 1000,
    classical_cards: int = 40,
    trees: int = 100,
    trufor_weights: str | Path | None = None,
    trufor_repo: str | Path | None = None,
    trufor_provenance: str | Path | None = None,
    accept_trufor_license: bool = False,
    ngiml_weights: str | Path | None = None,
    ngiml_repo: str | Path | None = None,
    ngiml_provenance: str | Path | None = None,
    accept_ngiml_license: bool = False,
) -> Path:
    """Train and evaluate edit detectors with source-document-disjoint partitions."""
    output = Path(output_dir)
    path = Path(manifest_path)
    if not path.is_file():
        _write_summary(output, [], f"Local AI-edit manifest is missing: {path}")
        return output
    if bootstrap_samples < 1 or classical_cards < 3 or trees < 1:
        raise ValueError(
            "bootstrap_samples, trees, and at least three classical cards are required"
        )
    examples = _read_manifest(path)
    train_groups, validation_groups, test_groups = _split_groups(examples, seed=seed)
    generator_a = [item for item in examples if item.generator_id == "A"]
    generator_b = [item for item in examples if item.generator_id == "B"]
    train_a = _select(generator_a, train_groups)
    validation_a = _select(generator_a, validation_groups)
    test_a = _select(generator_a, test_groups)
    classical_start = max(int(item.record.seed) for item in examples) + 1_000_000
    classical = _classical_examples(classical_start, classical_cards)
    _assert_no_overlap(
        {
            "generator_A_train": train_a,
            "generator_A_validation": validation_a,
            "generator_A_test": test_a,
            "generator_B_test": generator_b,
            "classical_train": classical,
        }
    )
    train_prepared = _prepare(train_a)
    validation_prepared = _prepare(validation_a)
    test_a_prepared = _prepare(test_a)
    test_b_prepared = _prepare(generator_b)
    classical_prepared = _prepare(classical)
    validation_genuine = [
        item for item in validation_prepared if item.example.record.label == "genuine"
    ]
    metrics: list[dict[str, Any]] = []
    provenance: list[dict[str, Any]] = [
        {
            "model": f"generator-{generator_id}",
            "source": model["model_id"],
            "version": model["revision"],
            "license": model["license"],
            "training_groups": len(
                {item.record.group_id for item in examples if item.generator_id == generator_id}
            ),
            "training_classes": "synthetic-only image generation",
            "seed": "stored per manifest row",
            "status": "pinned model metadata verified",
        }
        for generator_id, model in GENERATOR_MODELS.items()
    ]

    configurations = (
        (
            "patch-rf-generator-A",
            "in_distribution_generator_A",
            train_prepared,
            test_a_prepared,
            "generator_A_test",
        ),
        (
            "patch-rf-generator-A-plus-classical",
            "unseen_generator_B",
            [*train_prepared, *classical_prepared],
            test_b_prepared,
            "generator_B_test",
        ),
        (
            "patch-rf-classical-only",
            "unseen_attack_class_ai_edit",
            classical_prepared,
            test_a_prepared,
            "generator_A_ai_edit_test",
        ),
    )
    fitted: dict[str, tuple[Any, float]] = {}
    for index, (model_name, protocol, training, testing, dataset_name) in enumerate(
        configurations
    ):
        model = _fit_detector(training, seed=seed + index, trees=trees)
        val_scores, _ = _predict(model, validation_genuine)
        threshold = _threshold(
            [item.example.record for item in validation_genuine], val_scores
        )
        if protocol == "unseen_attack_class_ai_edit":
            testing = [
                item
                for item in testing
                if item.example.record.label == "genuine"
                or item.example.record.attack_type == "ai_edit"
            ]
        test_scores, test_heatmaps = _predict(model, testing)
        metrics.append(
            _metric_row(
                model_name,
                protocol,
                dataset_name,
                testing,
                test_scores,
                test_heatmaps,
                threshold,
                seed=seed + index,
                bootstrap_samples=bootstrap_samples,
            )
        )
        fitted[protocol] = (model, threshold)
        provenance.append(
            {
                "model": model_name,
                "source": "scikit-learn RandomForestClassifier over DocScreen patch features",
                "version": _package_version("scikit-learn"),
                "training_groups": len({item.example.record.group_id for item in training}),
                "training_classes": (
                    "generator A ai_edit"
                    if protocol == "in_distribution_generator_A"
                    else "generator A ai_edit plus classical"
                    if protocol == "unseen_generator_B"
                    else "classical attacks only"
                ),
                "seed": seed + index,
                "status": "completed",
            }
        )

    cross_model, cross_threshold = fitted["unseen_generator_B"]
    for index, condition in enumerate(
        ("jpeg", "resize", "print_scan", "jpeg_resize_print_scan")
    ):
        transformed = _prepare(_transformed(generator_b, condition, seed=seed + index * 1000))
        scores, heatmaps = _predict(cross_model, transformed)
        suffix = {
            "jpeg": "jpeg",
            "resize": "resize",
            "print_scan": "print_scan",
            "jpeg_resize_print_scan": "jpeg_resize_print_scan",
        }[condition]
        metrics.append(
            _metric_row(
                "patch-rf-generator-A-plus-classical",
                "unseen_generator_B_robustness",
                f"generator_B_{suffix}",
                transformed,
                scores,
                heatmaps,
                cross_threshold,
                seed=seed + 100 + index,
                bootstrap_samples=bootstrap_samples,
            )
        )

    zero_shot_sets = {
        "generator_A_test": test_a_prepared,
        "generator_B_test": test_b_prepared,
    }
    for condition in ("jpeg", "resize", "print_scan"):
        zero_shot_sets[f"generator_B_{condition}"] = _prepare(
            _transformed(generator_b, condition, seed=seed + 5000 + len(zero_shot_sets))
        )
    zero_shot_config = (
        (
            "trufor",
            trufor_weights,
            trufor_repo,
            trufor_provenance,
            accept_trufor_license,
        ),
        (
            "ngiml",
            ngiml_weights,
            ngiml_repo,
            ngiml_provenance,
            accept_ngiml_license,
        ),
    )
    for model_name, weights, repo, model_provenance, accepted in zero_shot_config:
        verified_weights, status = _verified_checkpoint(
            weights, model_provenance, license_accepted=accepted
        )
        if verified_weights is None:
            provenance.append(
                {
                    "model": f"zero-shot-{model_name}",
                    "source": "caller-supplied local checkpoint",
                    "version": "not verified",
                    "training_groups": 0,
                    "training_classes": "zero-shot",
                    "seed": "not applicable",
                    "status": status,
                }
            )
            continue
        try:
            validation_scores, _ = _zero_shot_predictions(
                model_name, verified_weights, repo, validation_genuine
            )
            threshold = _threshold(
                [item.example.record for item in validation_genuine], validation_scores
            )
            for evaluation_set, testing in zero_shot_sets.items():
                scores, heatmaps = _zero_shot_predictions(
                    model_name, verified_weights, repo, testing
                )
                metrics.append(
                    _metric_row(
                        f"zero-shot-{model_name}",
                        "zero_shot",
                        evaluation_set,
                        testing,
                        scores,
                        heatmaps,
                        threshold,
                        seed=seed + 9000,
                        bootstrap_samples=bootstrap_samples,
                    )
                )
            provenance.append(
                {
                    "model": f"zero-shot-{model_name}",
                    "source": str(
                        json.loads(Path(model_provenance).read_text(encoding="utf-8"))[
                            "source"
                        ]
                    ),
                    "version": str(
                        json.loads(Path(model_provenance).read_text(encoding="utf-8"))[
                            "version"
                        ]
                    ),
                    "training_groups": 0,
                    "training_classes": "zero-shot; validation used only for threshold selection",
                    "seed": "not applicable",
                    "status": "completed; checkpoint SHA-256 and licence verified",
                }
            )
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            provenance.append(
                {
                    "model": f"zero-shot-{model_name}",
                    "source": "caller-supplied local checkpoint",
                    "version": "verified file; inference failed",
                    "training_groups": 0,
                    "training_classes": "zero-shot",
                    "seed": "not applicable",
                    "status": f"not run: {type(error).__name__}: {error}",
                }
            )

    _write_csv(output / "ai_edit_detection_metrics.csv", metrics)
    _write_csv(output / "ai_edit_detection_provenance.csv", provenance)
    _write_summary(output, metrics)
    return output


def _assert_no_overlap(named: dict[str, Sequence[EditExample]]) -> None:
    group_sets = {
        name: {item.record.group_id for item in examples}
        for name, examples in named.items()
    }
    names = list(group_sets)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            overlap = group_sets[left] & group_sets[right]
            if overlap:
                raise ValueError(f"source-document leakage between {left} and {right}")


def _package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--classical-cards", type=int, default=40)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--trufor-weights", type=Path)
    parser.add_argument("--trufor-repo", type=Path)
    parser.add_argument("--trufor-provenance", type=Path)
    parser.add_argument("--accept-trufor-license", action="store_true")
    parser.add_argument("--ngiml-weights", type=Path)
    parser.add_argument("--ngiml-repo", type=Path)
    parser.add_argument("--ngiml-provenance", type=Path)
    parser.add_argument("--accept-ngiml-license", action="store_true")
    args = parser.parse_args()
    run_ai_edit_detection(
        args.manifest,
        output_dir=args.output_dir,
        seed=args.seed,
        bootstrap_samples=args.bootstrap_samples,
        classical_cards=args.classical_cards,
        trees=args.trees,
        trufor_weights=args.trufor_weights,
        trufor_repo=args.trufor_repo,
        trufor_provenance=args.trufor_provenance,
        accept_trufor_license=args.accept_trufor_license,
        ngiml_weights=args.ngiml_weights,
        ngiml_repo=args.ngiml_repo,
        ngiml_provenance=args.ngiml_provenance,
        accept_ngiml_license=args.accept_ngiml_license,
    )
    print(f"AI-edit results written under {args.output_dir}")


if __name__ == "__main__":
    main()
