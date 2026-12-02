"""Benchmark pretrained forensic modules on one manifest and its masks."""

from __future__ import annotations

import csv
import math
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from docscreen.core.base import EvidenceModule
from docscreen.core.config import load_config
from docscreen.core.reproducibility import set_seed
from docscreen.core.schemas import ModuleResult
from docscreen.data.loaders import _read_image
from docscreen.data.manifest import ManifestRecord, read_manifest
from docscreen.explain.metrics import intersection_over_union, pixel_auroc, pointing_game
from docscreen.face.consistency import FaceModule
from docscreen.forensics.ngiml_module import NGIMLModule
from docscreen.forensics.trufor_module import TruForModule
from docscreen.layout.ppdoclayout_module import PPDocLayoutModule
from docscreen.ocr.engine import PaddleOCREngine
from docscreen.ocr.module import OCRModule

ATTACKS = (
    "text_replace",
    "photo_replace",
    "copy_move",
    "splice",
    "inpaint_classical",
    "ai_edit",
)
CONDITIONS = (*ATTACKS, "clean", "degraded", "real_capture")


class _UnavailableModule(EvidenceModule):
    """Represent a requested model that cannot be constructed locally."""

    def __init__(self, module_name: str, reason: str) -> None:
        self.name = module_name
        self.reason = reason

    def run(self, image: np.ndarray, context: Mapping[str, Any]) -> ModuleResult:
        return ModuleResult(
            self.name,
            0.0,
            0.0,
            available=False,
            reasons=[self.reason],
            details={"error": self.reason},
        )


def _read_mask(record: ManifestRecord, manifest_dir: Path, shape: tuple[int, int]) -> np.ndarray:
    if not record.mask_path:
        return np.zeros(shape, dtype=np.uint8)
    path = Path(record.mask_path)
    path = path if path.is_absolute() else manifest_dir / path
    if path.suffix.lower() == ".npy":
        mask = np.load(path)
    else:
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return np.zeros(shape, dtype=np.uint8)
    return cv2.resize(
        (np.asarray(mask) > 0).astype(np.uint8),
        (shape[1], shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )


def _image_path(record: ManifestRecord, manifest_dir: Path) -> Path:
    path = Path(record.path)
    return path if path.is_absolute() else manifest_dir / path


def _condition_records(records: Sequence[ManifestRecord], condition: str) -> list[ManifestRecord]:
    if condition == "real_capture":
        return [
            record
            for record in records
            if record.source == "real"
            and record.location.casefold().replace("_", "-")
            not in {"midv2020", "midv-2020"}
        ]
    if condition == "ai_edit":
        return [
            record
            for record in records
            if record.source == "synthetic"
            and (
                record.attack_type == "ai_edit"
                or record.label == "genuine" and record.attack_type == "none"
            )
        ]
    if condition in ATTACKS:
        return [
            record
            for record in records
            if record.attack_type in {condition, "none", "quality"}
        ]
    if condition == "clean":
        return [record for record in records if record.attack_type == "none"]
    return [record for record in records if record.attack_type == "quality"]


def _binary_metrics(targets: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    """Calculate image-level metrics, returning NaN for undefined AUROC."""
    truth = np.asarray(targets, dtype=bool)
    scores = np.clip(np.asarray(probabilities, dtype=float), 0.0, 1.0)
    predicted = scores >= 0.5
    tp = float(np.logical_and(predicted, truth).sum())
    tn = float(np.logical_and(~predicted, ~truth).sum())
    fp = float(np.logical_and(predicted, ~truth).sum())
    fn = float(np.logical_and(~predicted, truth).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "image_auroc": _auroc(truth, scores),
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
    }


def _auroc(targets: np.ndarray, scores: np.ndarray) -> float:
    positives = np.asarray(scores)[np.asarray(targets, dtype=bool)]
    negatives = np.asarray(scores)[~np.asarray(targets, dtype=bool)]
    if not len(positives) or not len(negatives):
        return float("nan")
    comparisons = (positives[:, None] > negatives[None, :]).sum()
    ties = (positives[:, None] == negatives[None, :]).sum()
    return float((comparisons + 0.5 * ties) / (len(positives) * len(negatives)))


def _bootstrap(
    values: Sequence[float],
    metric: Callable[[np.ndarray], float],
    *,
    seed: int,
    samples: int,
) -> tuple[float, float]:
    data = np.asarray(values, dtype=float)
    if not len(data):
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(max(1, samples)):
        estimate = metric(data[rng.integers(0, len(data), len(data))])
        if math.isfinite(estimate):
            estimates.append(estimate)
    if not estimates:
        return float("nan"), float("nan")
    return float(np.percentile(estimates, 2.5)), float(np.percentile(estimates, 97.5))


def _mean_with_ci(
    values: Sequence[float],
    *,
    seed: int,
    samples: int,
    groups: Sequence[str] | None = None,
) -> tuple[float, float, float]:
    data = np.asarray(values, dtype=float)
    finite = np.isfinite(data)
    data = data[finite]
    if not len(data):
        return float("nan"), float("nan"), float("nan")
    if groups is None:
        group_values = data
    else:
        selected_groups = np.asarray(groups, dtype=object)[finite]
        group_values = np.asarray(
            [
                data[selected_groups == group].mean()
                for group in dict.fromkeys(selected_groups.tolist())
            ],
            dtype=float,
        )
    low, high = _bootstrap(group_values, np.mean, seed=seed, samples=samples)
    return float(group_values.mean()), low, high


def _binary_ci(
    targets: Sequence[bool],
    scores: Sequence[float],
    metric: str,
    *,
    seed: int,
    samples: int,
    groups: Sequence[str] | None = None,
) -> tuple[float, float]:
    truth = np.asarray(targets, dtype=bool)
    probabilities = np.asarray(scores, dtype=float)
    if not len(truth):
        return float("nan"), float("nan")
    group_ids = (
        np.asarray(groups, dtype=object)
        if groups is not None
        else np.arange(len(truth), dtype=object)
    )
    unique_groups = list(dict.fromkeys(group_ids.tolist()))
    indexes_by_group = {
        group: np.flatnonzero(group_ids == group) for group in unique_groups
    }
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(max(1, samples)):
        chosen_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        indices = np.concatenate([indexes_by_group[group] for group in chosen_groups])
        value = _binary_metrics(truth[indices], probabilities[indices])[metric]
        if math.isfinite(value):
            values.append(value)
    if not values:
        return float("nan"), float("nan")
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def _prediction_heatmap(result: ModuleResult, shape: tuple[int, int]) -> np.ndarray:
    if result.heatmap is None:
        heatmap = np.zeros(shape, dtype=np.float32)
        for region in result.regions:
            x, y, width, height = (
                int(round(value))
                for value in (region.x, region.y, region.w, region.h)
            )
            if max(x, y, width, height) <= 1:
                x, width = round(x * shape[1]), round(width * shape[1])
                y, height = round(y * shape[0]), round(height * shape[0])
            left, top = max(0, x), max(0, y)
            right, bottom = min(shape[1], x + width), min(shape[0], y + height)
            if right > left and bottom > top:
                heatmap[top:bottom, left:right] = np.maximum(
                    heatmap[top:bottom, left:right], region.score
                )
        return heatmap
    heatmap = np.asarray(result.heatmap, dtype=np.float32)
    if heatmap.ndim != 2:
        heatmap = np.squeeze(heatmap)
    return cv2.resize(np.clip(heatmap, 0.0, 1.0), (shape[1], shape[0]))


def _model_size(path: Path | None) -> float:
    if path is None or not path.exists():
        return float("nan")
    size = (
        sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
        if path.is_dir()
        else path.stat().st_size
    )
    return float(size / (1024 * 1024))


def _configured_path(value: object, default: str) -> Path:
    path = Path(str(value or default))
    return path if path.is_absolute() else Path(__file__).resolve().parents[2] / path


def _build_modules(
    *,
    unet_checkpoint: str | Path | None,
    trufor_weights: str | Path | None,
    trufor_repo: str | Path | None,
    ngiml_weights: str | Path | None,
    ngiml_repo: str | Path | None,
    paddleocr_detection: str | Path | None = None,
    paddleocr_recognition: str | Path | None = None,
    ppdoclayout_weights: str | Path | None = None,
    insightface_weights: str | Path | None = None,
    include_classical: bool,
) -> tuple[dict[str, EvidenceModule], dict[str, Path | None]]:
    modules: dict[str, EvidenceModule] = {}
    sizes: dict[str, Path | None] = {}
    config = load_config()
    model_config = config.models
    weights = model_config.get("weights", {})
    weights = weights if isinstance(weights, Mapping) else {}
    paddle_detection = _configured_path(
        paddleocr_detection or weights.get("paddleocr_detection"),
        "weights/paddleocr/det",
    )
    paddle_recognition = _configured_path(
        paddleocr_recognition or weights.get("paddleocr_recognition"),
        "weights/paddleocr/rec",
    )
    layout_weights = _configured_path(
        ppdoclayout_weights or weights.get("pp_doclayoutv3"),
        "weights/pp_doclayoutv3/model.pdmodel",
    )
    face_weights = _configured_path(
        insightface_weights or weights.get("insightface_buffalo_l"),
        "weights/insightface/models/buffalo_l",
    )
    try:
        if unet_checkpoint is None:
            raise ValueError("U-Net checkpoint was not supplied")
        from docscreen.forensics.deep import DeepForensicsModule

        modules["unet"] = DeepForensicsModule(unet_checkpoint, device="cpu")
        sizes["unet"] = Path(unet_checkpoint)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        modules["unet"] = _UnavailableModule("unet", f"U-Net unavailable: {error}")
        sizes["unet"] = Path(unet_checkpoint) if unet_checkpoint else None
    try:
        checkpoint = _configured_path(
            trufor_weights or weights.get("trufor"), "weights/trufor/trufor.pth"
        )
        repository = trufor_repo or model_config.get("trufor_repo")
        modules["trufor"] = TruForModule(
            checkpoint, repo_path=repository, device="cpu"
        )
        sizes["trufor"] = checkpoint
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        modules["trufor"] = _UnavailableModule("trufor", f"TruFor unavailable: {error}")
        sizes["trufor"] = Path(trufor_weights) if trufor_weights else None
    try:
        ngiml_config = model_config.get("ngiml", {})
        ngiml_config = ngiml_config if isinstance(ngiml_config, Mapping) else {}
        checkpoint = _configured_path(
            ngiml_weights or weights.get("ngiml"),
            "weights/ngiml/CASIA2-EffNet-42.pt",
        )
        repository = ngiml_repo or ngiml_config.get("inference_repo")
        modules["ngiml"] = NGIMLModule(
            checkpoint, repo_path=repository, device="cpu"
        )
        sizes["ngiml"] = checkpoint
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        modules["ngiml"] = _UnavailableModule("ngiml", f"NGIML unavailable: {error}")
        sizes["ngiml"] = Path(ngiml_weights) if ngiml_weights else None
    if paddle_detection.is_dir() and paddle_recognition.is_dir():
        try:
            section = config.ocr
            engine = PaddleOCREngine(
                languages=tuple(section.get("languages", ("en",))),
                max_image_side=int(section.get("max_image_side", 1600)),
                model_name=str(section.get("model", "PP-OCRv5")),
                device="cpu",
                detection_model_dir=str(paddle_detection),
                recognition_model_dir=str(paddle_recognition),
                fallback_to_easyocr=False,
            )
            modules["paddleocr"] = OCRModule(engine)
            sizes["paddleocr"] = paddle_detection.parent
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            modules["paddleocr"] = _UnavailableModule(
                "paddleocr", f"PaddleOCR unavailable: {error}"
            )
            sizes["paddleocr"] = paddle_detection.parent
    else:
        modules["paddleocr"] = _UnavailableModule(
            "paddleocr",
            "PaddleOCR local detection/recognition weights are missing",
        )
        sizes["paddleocr"] = paddle_detection.parent
    if layout_weights.is_file():
        try:
            templates = Path(__file__).resolve().parents[2] / "configs" / "layout_templates"
            modules["pp_doclayoutv3"] = PPDocLayoutModule(
                templates, weights_path=layout_weights
            )
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            modules["pp_doclayoutv3"] = _UnavailableModule(
                "pp_doclayoutv3", f"PP-DocLayoutV3 unavailable: {error}"
            )
        sizes["pp_doclayoutv3"] = layout_weights.parent
    else:
        modules["pp_doclayoutv3"] = _UnavailableModule(
            "pp_doclayoutv3", f"PP-DocLayoutV3 weights are missing: {layout_weights}"
        )
        sizes["pp_doclayoutv3"] = layout_weights
    if face_weights.is_dir():
        modules["insightface_buffalo_l"] = FaceModule(
            weights_path=face_weights,
            min_face_size=int(config.face.get("min_face_size", 32)),
            det_size=tuple(config.face.get("detection_size", (640, 640))),
            use_pretrained=True,
        )
    else:
        modules["insightface_buffalo_l"] = _UnavailableModule(
            "insightface_buffalo_l",
            f"InsightFace buffalo_l weights are missing: {face_weights}",
        )
    sizes["insightface_buffalo_l"] = face_weights
    if include_classical:
        from docscreen.forensics.classical import ClassicalForensicsModule

        modules["classical"] = ClassicalForensicsModule()
        sizes["classical"] = None
    return modules, sizes


def _plot(rows: list[dict[str, Any]], output_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    labels = [f"{row['model']}:{row['condition']}" for row in rows]
    figure, axes = plt.subplots(1, 2, figsize=(max(10, len(labels) * 0.45), 5))
    for axis, metric, title in (
        (axes[0], "image_auroc", "Image AUROC"),
        (axes[1], "pixel_iou", "Pixel IoU"),
    ):
        axis.bar(
            np.arange(len(labels)),
            [row.get(metric, float("nan")) for row in rows],
        )
        axis.set_xticks(np.arange(len(labels)), labels, rotation=75, ha="right", fontsize=7)
        axis.set_ylim(0, 1)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_dir / "metrics.png", dpi=160)
    plt.close(figure)


def _summary(rows: list[dict[str, Any]], output: Path) -> None:
    lines = [
        "# Pretrained forensic benchmark",
        "",
        "Scores below 0.50 are weak; AUROC below 0.70 or pixel IoU below "
        "0.10 is reported as a failure.",
        "",
    ]
    for model in sorted({str(row["model"]) for row in rows}):
        model_rows = [row for row in rows if row["model"] == model]
        not_run = [row for row in model_rows if row.get("status") == "not run"]
        if not_run:
            reasons = sorted({str(row.get("reason", "")) for row in not_run if row.get("reason")})
            lines.append(
                f"- **{model}: not run** on {len(not_run)} evaluation set(s)"
                + (f" ({'; '.join(reasons)})." if reasons else ".")
            )
            continue
        failures = [
            str(row["condition"])
            for row in model_rows
            if (
                (math.isfinite(float(row["image_auroc"])) and row["image_auroc"] < 0.70)
                or (math.isfinite(float(row["pixel_iou"])) and row["pixel_iou"] < 0.10)
            )
        ]
        if failures:
            lines.append(f"- **{model} fails on:** {', '.join(failures)}.")
        else:
            lines.append(f"- **{model}:** no failure crossed the configured thresholds.")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_benchmark(
    manifest: str | Path,
    *,
    output_dir: str | Path = "results/pretrained_benchmark",
    unet_checkpoint: str | Path | None = None,
    trufor_weights: str | Path | None = None,
    trufor_repo: str | Path | None = None,
    ngiml_weights: str | Path | None = None,
    ngiml_repo: str | Path | None = None,
    paddleocr_detection: str | Path | None = None,
    paddleocr_recognition: str | Path | None = None,
    ppdoclayout_weights: str | Path | None = None,
    insightface_weights: str | Path | None = None,
    include_classical: bool = False,
    bootstrap_samples: int = 1000,
    seed: int = 42,
) -> Path:
    """Evaluate configured forensic modules and write CSV, plots, and summary."""
    set_seed(seed)
    manifest_path = Path(manifest)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records = read_manifest(manifest_path)
    modules, sizes = _build_modules(
        unet_checkpoint=unet_checkpoint,
        trufor_weights=trufor_weights,
        trufor_repo=trufor_repo,
        ngiml_weights=ngiml_weights,
        ngiml_repo=ngiml_repo,
        paddleocr_detection=paddleocr_detection,
        paddleocr_recognition=paddleocr_recognition,
        ppdoclayout_weights=ppdoclayout_weights,
        insightface_weights=insightface_weights,
        include_classical=include_classical,
    )
    rows: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        selected = _condition_records(records, condition)
        if not selected:
            for model_name in modules:
                rows.append(
                    {
                        "model": model_name,
                        "condition": condition,
                        "status": "not run",
                        "reason": "no matching records in the supplied test manifest",
                        "available": 0,
                        "n_images": 0,
                        "n_source_documents": 0,
                        "model_size_mb": _model_size(sizes[model_name]),
                        "seconds_per_image": float("nan"),
                        "cpu_time_includes_initial_load": False,
                        "image_auroc": float("nan"),
                    }
                )
            continue
        for model_name, module in modules.items():
            image_targets: list[bool] = []
            image_scores: list[float] = []
            ious: list[float] = []
            pixel_aurocs: list[float] = []
            pointing: list[float] = []
            score_groups: list[str] = []
            spatial_groups: list[str] = []
            durations: list[float] = []
            available = False
            unavailable_reasons: list[str] = []
            for record in selected:
                image = _read_image(_image_path(record, manifest_path.parent))
                mask = _read_mask(record, manifest_path.parent, image.shape[:2])
                start = time.process_time()
                try:
                    result = module.run(
                        image,
                        {
                            "attack_type": record.attack_type,
                            "document_type": record.doc_type,
                            "doc_type": record.doc_type,
                        },
                    )
                except Exception as error:
                    result = ModuleResult(
                        model_name,
                        None,
                        0.0,
                        available=False,
                        reasons=[f"{type(error).__name__}: {error}"],
                    )
                durations.append(time.process_time() - start)
                available = available or result.available
                if result.score is None:
                    unavailable_reasons.extend(result.reasons)
                    continue
                image_targets.append(record.label == "forged")
                image_scores.append(float(result.score))
                score_groups.append(record.group_id)
                heatmap = _prediction_heatmap(result, image.shape[:2])
                if mask.any():
                    ious.append(intersection_over_union(heatmap, mask, threshold=0.5))
                    pixel_aurocs.append(pixel_auroc(heatmap, mask))
                    pointing.append(float(pointing_game(heatmap, mask)))
                    spatial_groups.append(record.group_id)
            image_values = (
                _binary_metrics(np.asarray(image_targets), np.asarray(image_scores))
                if image_targets
                else {"image_auroc": float("nan"), "f1": float("nan"), "fpr": float("nan")}
            )
            row: dict[str, Any] = {
                "model": model_name,
                "condition": condition,
                "available": int(available),
                "status": "completed" if available else "not run",
                "reason": "" if available else (
                    "; ".join(dict.fromkeys(unavailable_reasons))
                    or "model did not produce evidence"
                ),
                "n_images": len(selected),
                "n_source_documents": len({record.group_id for record in selected}),
                "model_size_mb": _model_size(sizes[model_name]),
                "seconds_per_image": (
                    float(np.mean(durations)) if available else float("nan")
                ),
                "cpu_time_includes_initial_load": bool(available),
            }
            for metric, value in image_values.items():
                row[metric] = value
                low, high = _binary_ci(
                    image_targets,
                    image_scores,
                    metric,
                    seed=seed,
                    samples=bootstrap_samples,
                    groups=score_groups,
                )
                row[f"{metric}_ci_low"] = low
                row[f"{metric}_ci_high"] = high
            for metric, values in (
                ("pixel_iou", ious),
                ("pixel_auroc", pixel_aurocs),
                ("pointing_game_hit_rate", pointing),
            ):
                value, low, high = _mean_with_ci(
                    values,
                    seed=seed + len(rows),
                    samples=bootstrap_samples,
                    groups=spatial_groups,
                )
                row[metric] = value
                row[f"{metric}_ci_low"] = low
                row[f"{metric}_ci_high"] = high
            rows.append(row)
    csv_path = output / "metrics.csv"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            fields = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    else:
        csv_path.write_text("", encoding="utf-8")
    _plot(rows, output)
    _summary(rows, output / "summary.md")
    return csv_path


__all__ = ["run_benchmark"]
