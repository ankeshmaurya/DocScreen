"""Train LightGBM fusion from cached outputs and measure module ablations."""

from __future__ import annotations

import csv
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from docscreen.core.schemas import ModuleResult
from docscreen.fusion.features import DEFAULT_MODULES, feature_matrix, modules_without
from docscreen.fusion.models import LightGBMFusion


def _load_cache(path: str | Path) -> tuple[list[list[ModuleResult]], np.ndarray]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = [
        [
            ModuleResult(
                item["name"],
                float(item["score"]),
                float(item["confidence"]),
                item.get("available", True),
                item.get("reasons", []),
                heatmap=item.get("heatmap"),
                details=item.get("details", {}),
            )
            for item in row
        ]
        for row in payload["rows"]
    ]
    return rows, np.asarray(payload["labels"], dtype=int)


def _auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    positive = scores[labels.astype(bool)]
    negative = scores[~labels.astype(bool)]
    if not len(positive) or not len(negative):
        return 0.5
    greater = (positive[:, None] > negative[None, :]).sum()
    ties = (positive[:, None] == negative[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(positive) * len(negative)))


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _write_shap_summary(
    values: np.ndarray, names: tuple[str, ...], output_dir: Path
) -> None:
    mean_abs = np.mean(np.abs(values), axis=0)
    order = np.argsort(mean_abs)[::-1]
    with (output_dir / "shap_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("feature", "mean_abs_shap", "rank"))
        writer.writeheader()
        for rank, index in enumerate(order, 1):
            writer.writerow(
                {
                    "feature": names[index],
                    "mean_abs_shap": float(mean_abs[index]),
                    "rank": rank,
                }
            )
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    count = min(20, len(order))
    figure, axis = plt.subplots(figsize=(8, max(4, count * 0.3)))
    indices = order[:count][::-1]
    axis.barh(np.arange(count), mean_abs[indices])
    axis.set_yticks(np.arange(count), [names[index] for index in indices])
    axis.set_xlabel("Mean absolute SHAP contribution")
    axis.set_title("LightGBM fusion feature contributions")
    figure.tight_layout()
    figure.savefig(output_dir / "shap_summary.png", dpi=160)
    plt.close(figure)


def run_fusion_ablation(
    cache_path: str | Path,
    *,
    output_dir: str | Path = "results",
    ablations: tuple[str, ...] | list[str] | None = None,
    seed: int = 42,
) -> Path:
    """Train LightGBM fusion, explain it, and write single-module ablation AUROCs."""
    np.random.seed(seed)
    rows, labels = _load_cache(cache_path)
    selected = tuple(ablations or DEFAULT_MODULES)
    unknown = set(selected) - set(DEFAULT_MODULES)
    if unknown:
        raise ValueError(f"unsupported ablation modules: {', '.join(sorted(unknown))}")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    full_matrix, full_names = feature_matrix(rows, module_names=DEFAULT_MODULES)
    full_model = LightGBMFusion()
    full_model.fit(full_matrix, labels)
    with (output / "fusion_lightgbm.pkl").open("wb") as handle:
        pickle.dump(
            {"model": full_model, "feature_names": full_names, "module_names": DEFAULT_MODULES},
            handle,
        )
    shap_values = full_model.shap_values(full_matrix)
    _write_shap_summary(shap_values, full_names, output)
    scores = full_model.predict_proba(full_matrix)
    documents = []
    for index, contributions in enumerate(shap_values):
        order = np.argsort(np.abs(contributions))[::-1][:10]
        documents.append(
            {
                "document_index": index,
                "risk": float(scores[index]),
                "label": int(labels[index]),
                "contributions": [
                    {
                        "feature": full_names[feature_index],
                        "shap": float(contributions[feature_index]),
                    }
                    for feature_index in order
                ],
            }
        )
    (output / "shap_documents.json").write_text(
        json.dumps(documents, indent=2, default=_json_value), encoding="utf-8"
    )
    ablation_rows = []
    for removed in ("none", *selected):
        module_names = (
            DEFAULT_MODULES if removed == "none" else modules_without(removed, DEFAULT_MODULES)
        )
        matrix, names = feature_matrix(rows, module_names=module_names)
        model = LightGBMFusion()
        model.fit(matrix, labels)
        ablation_rows.append(
            {
                "removed_module": removed,
                "auroc": _auroc(labels, model.predict_proba(matrix)),
                "n_documents": len(labels),
                "feature_count": len(names),
            }
        )
    result_path = output / "fusion_ablation.csv"
    with result_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ablation_rows[0]))
        writer.writeheader()
        writer.writerows(ablation_rows)
    return result_path


__all__ = ["run_fusion_ablation"]
