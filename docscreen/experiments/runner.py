"""Reproducible YAML-driven experiments for the proposal research questions."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from docscreen.baselines import (
    MobileNetClassifier,
    OCRRulesBaseline,
    ProposedBaseline,
    ResNetClassifier,
)
from docscreen.core.reproducibility import set_seed
from docscreen.data.manifest import ManifestRecord, read_manifest
from docscreen.data.splits import (
    leave_attack_out,
    leave_document_type_out,
    random_stratified,
    synthetic_train_real_test,
)
from docscreen.explain.metrics import intersection_over_union, pixel_auroc, pointing_game

SYSTEMS = ("resnet_clf", "mobilenet_clf", "ocr_rules", "proposed")
ATTACKS = (
    "text_replace",
    "photo_replace",
    "copy_move",
    "splice",
    "inpaint_classical",
    "ai_edit",
)
DOC_TYPES = ("aadhaar", "pan", "passport", "driving_licence")


@dataclass(frozen=True)
class Partition:
    """Train, validation, and test records for one experiment."""

    train: list[ManifestRecord]
    validation: list[ManifestRecord]
    test: list[ManifestRecord]


def _baseline(name: str, settings: dict[str, Any], disabled: set[str] | None = None) -> Any:
    common = {
        "image_size": int(settings.get("image_size", 64)),
        "epochs": int(settings.get("epochs", 1)),
        "batch_size": int(settings.get("batch_size", 4)),
        "learning_rate": float(settings.get("learning_rate", 1e-3)),
        "seed": int(settings.get("seed", 42)),
        "device": str(settings.get("device", "cpu")),
    }
    if name == "resnet_clf":
        return ResNetClassifier(**common)
    if name == "mobilenet_clf":
        return MobileNetClassifier(**common)
    if name == "ocr_rules":
        return OCRRulesBaseline()
    if name == "proposed":
        return ProposedBaseline(str(settings.get("document_type", "unknown")), disabled)
    raise ValueError(f"unknown baseline: {name}")


def _binary_metrics(targets: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    """Calculate threshold and ranking metrics without hiding degenerate cases."""
    targets = np.asarray(targets, dtype=bool)
    probabilities = np.clip(np.asarray(probabilities, dtype=float), 0, 1)
    predictions = probabilities >= 0.5
    tp = float(np.logical_and(predictions, targets).sum())
    tn = float(np.logical_and(~predictions, ~targets).sum())
    fp = float(np.logical_and(predictions, ~targets).sum())
    fn = float(np.logical_and(~predictions, targets).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    fnr = fn / (fn + tp) if fn + tp else 0.0
    accuracy = (tp + tn) / max(1.0, len(targets))
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    order = np.argsort(probabilities)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(order), dtype=float) + 1
    positives = targets.sum()
    negatives = (~targets).sum()
    auroc = (
        float((ranks[targets].sum() - positives * (positives + 1) / 2) / (positives * negatives))
        if positives and negatives
        else 0.5
    )
    thresholds = np.unique(np.r_[0.0, probabilities, 1.0])
    distances = []
    for threshold in thresholds:
        predicted = probabilities >= threshold
        false_positive = np.logical_and(predicted, ~targets).sum() / max(1, negatives)
        false_negative = np.logical_and(~predicted, targets).sum() / max(1, positives)
        distances.append(
            (abs(false_positive - false_negative), (false_positive + false_negative) / 2)
        )
    eer = min(distances, key=lambda value: value[0])[1]
    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auroc": auroc,
        "fpr": float(fpr),
        "fnr": float(fnr),
        "eer": float(eer),
    }


def bootstrap_intervals(
    targets: np.ndarray,
    probabilities: np.ndarray,
    *,
    seed: int,
    samples: int = 1000,
) -> dict[str, tuple[float, float]]:
    """Return deterministic percentile bootstrap intervals for every metric."""
    rng = np.random.default_rng(seed)
    values = {name: [] for name in _binary_metrics(targets, probabilities)}
    if len(targets) == 0:
        return {name: (0.0, 0.0) for name in values}
    for _ in range(max(1, samples)):
        indices = rng.integers(0, len(targets), len(targets))
        for name, value in _binary_metrics(targets[indices], probabilities[indices]).items():
            values[name].append(value)
    return {
        name: (float(np.percentile(items, 2.5)), float(np.percentile(items, 97.5)))
        for name, items in values.items()
    }


def _write_table(rows: list[dict[str, Any]], output: Path) -> None:
    """Write both a CSV table and an escaped LaTeX table."""
    output.with_suffix(".csv").write_text(
        "".join(
            [
                ",".join(rows[0].keys()) + "\n",
                *[",".join(str(row.get(key, "")) for key in rows[0]) + "\n" for row in rows],
            ]
        )
        if rows
        else "",
        encoding="utf-8",
    )
    if rows:
        columns = list(rows[0])
        latex = [
            "\\begin{tabular}{" + "l" * len(columns) + "}",
            " & ".join(columns) + r" \\",
            "\\hline",
        ]
        latex.extend(
            " & ".join(str(row.get(key, "")).replace("_", r"\_") for key in columns) + r" \\"
            for row in rows
        )
        latex.append("\\end{tabular}")
        output.with_suffix(".tex").write_text("\n".join(latex), encoding="utf-8")


def _plots(rows: list[dict[str, Any]], output: Path) -> None:
    """Write ROC and DET plots when Matplotlib is available."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for row in rows:
        targets = np.asarray(row["_targets"], dtype=bool)
        probabilities = np.asarray(row["_probabilities"], dtype=float)
        thresholds = np.r_[np.inf, np.sort(np.unique(probabilities))[::-1], -np.inf]
        tpr, fpr, fnr = [], [], []
        for threshold in thresholds:
            predicted = probabilities >= threshold
            positives = max(1, targets.sum())
            negatives = max(1, (~targets).sum())
            tpr.append(np.logical_and(predicted, targets).sum() / positives)
            fpr.append(np.logical_and(predicted, ~targets).sum() / negatives)
            fnr.append(np.logical_and(~predicted, targets).sum() / positives)
        label = f"{row['experiment']}:{row['system']}"
        axes[0].plot(fpr, tpr, label=label)
        axes[1].plot(fpr, fnr, label=label)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    axes[1].set(xlabel="False positive rate", ylabel="False negative rate", title="DET")
    for axis in axes:
        axis.grid(True, alpha=0.3)
    axes[1].legend(fontsize=6)
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def _confusion_plot(rows: list[dict[str, Any]], output: Path) -> None:
    """Write a compact confusion-matrix figure for the reported rows."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    figure, axis = plt.subplots(figsize=(4, 4))
    matrix = np.zeros((2, 2), dtype=int)
    for row in rows:
        targets = np.asarray(row["_targets"], dtype=bool)
        predictions = np.asarray(row["_probabilities"]) >= 0.5
        matrix += np.array(
            [
                [
                    np.logical_and(~targets, ~predictions).sum(),
                    np.logical_and(~targets, predictions).sum(),
                ],
                [
                    np.logical_and(targets, ~predictions).sum(),
                    np.logical_and(targets, predictions).sum(),
                ],
            ]
        )
    axis.imshow(matrix, cmap="Greys")
    axis.set_xticks((0, 1), labels=("genuine", "forged"))
    axis.set_yticks((0, 1), labels=("genuine", "forged"))
    for (row, column), value in np.ndenumerate(matrix):
        axis.text(column, row, str(value), ha="center", va="center")
    axis.set_title("Confusion matrix")
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def _partition(
    records: list[ManifestRecord], root: Path, protocol: str, held_out: str, seed: int
) -> Partition:
    """Materialize one protocol and return its records."""
    path = root / f"{protocol}_{held_out or 'all'}.csv"
    if protocol == "random_stratified":
        random_stratified(records, path, seed=seed)
    elif protocol == "leave_document_type_out":
        leave_document_type_out(records, path, held_out)
    elif protocol == "leave_attack_out":
        leave_attack_out(records, path, held_out)
    elif protocol == "synthetic_train_real_test":
        synthetic_train_real_test(records, path)
    else:
        raise ValueError(f"unknown protocol: {protocol}")
    split = read_manifest(path)
    train = [record for record in split if record.split == "train"]
    test = [record for record in split if record.split == "test"]
    validation = [record for record in split if record.split == "validation"]
    return Partition(train, validation or train, test)


def _review_template(output: Path) -> None:
    output.write_text(
        "image_id,reviewer_id,condition,predicted_label,correct,confidence,notes\n"
        "# condition must be with_heatmap or without_heatmap\n",
        encoding="utf-8",
    )
    output.with_name("reviewer_study_instructions.md").write_text(
        "# Reviewer study\n\n"
        "Show each randomized document to reviewers twice in counterbalanced order: "
        "once with the heat map and ranked reasons, and once without them. Record one "
        "row per review in `reviewer_study.csv`. Do not reveal ground truth during review. "
        "Compare accuracy and completion time between conditions.\n",
        encoding="utf-8",
    )


def _mixed_partition(
    partition: Partition, records: list[ManifestRecord], fraction: float, seed: int
) -> Partition:
    """Add a deterministic fraction of real records to a synthetic training split."""
    real = [record for record in records if record.source == "real"]
    rng = np.random.default_rng(seed)
    count = min(len(real), max(0, int(round(len(real) * fraction))))
    selected = [real[index] for index in rng.permutation(len(real))[:count]]
    return Partition(partition.train + selected, partition.validation, partition.test)


def _localization(records: list[ManifestRecord], document_type: str) -> dict[str, float]:
    """Evaluate the proposed heatmap wherever a ground-truth mask is available."""
    import cv2

    from docscreen.core.screening import screen_document
    from docscreen.data.loaders import _read_image
    from docscreen.ocr.engine import OCRResult, StaticOCREngine

    values = {"iou": [], "pointing_game": [], "pixel_auroc": []}
    try:
        import easyocr  # noqa: F401

        ocr_engine = None
    except ImportError:
        ocr_engine = StaticOCREngine(OCRResult("", 0.0, ()))
    for record in records:
        if not record.mask_path or not Path(record.mask_path).exists():
            continue
        image = _read_image(Path(record.path))
        report = screen_document(image, document_type=document_type, ocr_engine=ocr_engine)
        if report.heatmap is None:
            continue
        mask = _read_image(Path(record.mask_path))
        mask = np.asarray(mask)
        if mask.ndim == 3:
            mask = mask[..., 0]
        heatmap = np.asarray(report.heatmap, dtype=float)
        heatmap = cv2.resize(heatmap, (mask.shape[1], mask.shape[0]))
        values["iou"].append(intersection_over_union(heatmap, mask))
        values["pointing_game"].append(float(pointing_game(heatmap, mask)))
        values["pixel_auroc"].append(pixel_auroc(heatmap, mask))
    return {key: float(np.mean(value)) if value else 0.0 for key, value in values.items()}


def run_experiments(config_path: str | Path) -> Path:
    """Execute every configured research question and return its result directory."""
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    seed = int(config.get("seed", 42))
    set_seed(seed)
    experiment_id = str(config.get("experiment_id", time.strftime("%Y%m%d_%H%M%S")))
    output = Path(config.get("output_root", "results")) / experiment_id
    output.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(config["manifest"])
    settings = dict(config.get("baselines", {}))
    settings["seed"] = seed
    samples = int(config.get("bootstrap_samples", 1000))
    work = output / "manifests"
    work.mkdir()
    all_rows: list[dict[str, Any]] = []
    localization_rows: list[dict[str, Any]] = []
    protocols = config.get("protocols", ["random_stratified"])
    for protocol_config in protocols:
        protocol = str(
            protocol_config if isinstance(protocol_config, str) else protocol_config["name"]
        )
        held_values = [""]
        if protocol == "leave_attack_out":
            held_values = list(ATTACKS)
        elif protocol == "leave_document_type_out":
            held_values = list(DOC_TYPES)
        for held_out in held_values:
            partition = _partition(manifest, work, protocol, held_out, seed)
            question = (
                "RQ3"
                if protocol == "leave_attack_out"
                else "unseen_document_types"
                if protocol == "leave_document_type_out"
                else "RQ2"
                if protocol == "synthetic_train_real_test"
                else "RQ1"
            )
            experiments = [(question, system, set()) for system in SYSTEMS]
            if protocol == "random_stratified":
                experiments.extend(
                    ("RQ1_ablation", "proposed", {module})
                    for module in config.get("ablation_modules", [])
                )
            for _experiment, system, disabled in experiments:
                for variant, current_partition in (
                    (question, partition),
                    (
                        "RQ2_mixed_real",
                        _mixed_partition(
                            partition, manifest, float(config.get("real_mix_fraction", 0.0)), seed
                        ),
                    )
                    if protocol == "synthetic_train_real_test"
                    and float(config.get("real_mix_fraction", 0.0)) > 0
                    else (None, None),
                ):
                    if variant is None:
                        continue
                    baseline = _baseline(system, settings, disabled)
                    baseline.fit(current_partition.train)
                    targets = np.asarray(
                        [record.label == "forged" for record in current_partition.test]
                    )
                    probabilities = baseline.predict_proba(
                        [record.path for record in current_partition.test]
                    )
                    metrics = _binary_metrics(targets, probabilities)
                    intervals = bootstrap_intervals(
                        targets, probabilities, seed=seed, samples=samples
                    )
                    row: dict[str, Any] = {
                        "experiment": f"{variant}_{protocol}_{held_out or 'all'}",
                        "system": system
                        if not disabled
                        else f"{system}_without_{next(iter(disabled))}",
                        "protocol": protocol,
                        "held_out": held_out,
                        "model_size_mb": baseline.model_size_mb,
                        "inference_time_ms": baseline.inference_time_ms,
                        **metrics,
                    }
                    for metric, (lower, upper) in intervals.items():
                        row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = lower, upper
                    row["_targets"], row["_probabilities"] = (
                        targets.tolist(),
                        probabilities.tolist(),
                    )
                    all_rows.append(row)
            if protocol == "random_stratified":
                localization = _localization(
                    partition.test, str(settings.get("document_type", "unknown"))
                )
                localization_rows.append({"experiment": "RQ4_localization", **localization})
    public_rows = [
        {key: value for key, value in row.items() if not key.startswith("_")} for row in all_rows
    ]
    _write_table(public_rows, output / "results")
    _write_table(localization_rows, output / "localization")
    (output / "results.json").write_text(json.dumps(public_rows, indent=2), encoding="utf-8")
    _plots(all_rows, output / "roc_det.png")
    _confusion_plot(all_rows, output / "confusion_matrix.png")
    _review_template(output / "reviewer_study.csv")
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    summary = _summary(public_rows)
    (output / "summary.md").write_text(summary, encoding="utf-8")
    return output


def _summary(rows: list[dict[str, Any]]) -> str:
    """Answer the research questions from the generated table, including caveats."""
    if not rows:
        return "# Experiment summary\n\nNo test rows were produced.\n"
    best = max(rows, key=lambda row: float(row["auroc"]))
    rq1 = (
        f"- RQ1: the highest AUROC in the executed runs was `{best['system']}` "
        f"at `{float(best['auroc']):.3f}`."
    )
    random_rows = [row for row in rows if row["protocol"] == "random_stratified"]
    synthetic_rows = [row for row in rows if row["protocol"] == "synthetic_train_real_test"]
    proposed_random = next(
        (float(row["auroc"]) for row in random_rows if row["system"] == "proposed"), None
    )
    proposed_synthetic = next(
        (float(row["auroc"]) for row in synthetic_rows if row["system"] == "proposed"), None
    )
    if proposed_random is not None and proposed_synthetic is not None:
        gap = proposed_random - proposed_synthetic
        rq2 = (
            f"- RQ2: the proposed synthetic-to-real AUROC gap was `{gap:.3f}` "
            f"(random `{proposed_random:.3f}` versus synthetic-to-real "
            f"`{proposed_synthetic:.3f}`)."
        )
    else:
        rq2 = "- RQ2: no comparable proposed random and synthetic-to-real rows were available."
    attack_rows = [
        row for row in rows if row["protocol"] == "leave_attack_out" and row["system"] == "proposed"
    ]
    drops = []
    for row in attack_rows:
        attack = row["held_out"]
        baseline = next(
            (
                float(candidate["auroc"])
                for candidate in random_rows
                if candidate["system"] == "proposed"
            ),
            None,
        )
        if baseline is not None:
            drops.append(f"{attack}={baseline - float(row['auroc']):.3f}")
    rq3 = (
        "- RQ3: proposed AUROC drops on unseen attacks were " + ", ".join(drops) + "."
        if drops
        else "- RQ3: no leave-one-attack-out proposed rows were available."
    )
    rq4 = (
        "- RQ4: localization and reviewer-study templates are provided; reviewer "
        "outcomes are not claimed until the CSV is populated."
    )
    return (
        "# Experiment summary\n\n"
        + "\n".join((rq1, rq2, rq3, rq4))
        + (
            "\n\nNegative-result note: empty or degenerate splits use explicit "
            "zero/0.5 metrics rather than silently dropping a result.\n"
        )
    )


def main() -> None:
    """Run experiments from a YAML configuration."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(run_experiments(args.config))


if __name__ == "__main__":
    main()
