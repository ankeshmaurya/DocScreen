"""Train and compare all proposal baselines on leakage-safe manifests."""

from __future__ import annotations

import argparse
import csv
import json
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
from docscreen.data.manifest import read_manifest
from docscreen.data.splits import (
    leave_attack_out,
    leave_document_type_out,
    random_stratified,
    synthetic_train_real_test,
)


def train_and_evaluate(
    manifest_train: str | Path,
    manifest_validation: str | Path,
    manifest_test: str | Path,
    *,
    config: dict[str, Any] | None = None,
) -> dict[str, dict[str, float]]:
    """Fit every baseline and return size, latency, and test accuracy."""
    settings = config or {}
    seed = int(settings.get("seed", 42))
    set_seed(seed)
    train_records = read_manifest(manifest_train)
    test_records = read_manifest(manifest_test)
    images = [record.path for record in test_records]
    targets = np.asarray([record.label == "forged" for record in test_records])
    common = {
        "image_size": int(settings.get("image_size", 64)),
        "epochs": int(settings.get("epochs", 1)),
        "batch_size": int(settings.get("batch_size", 4)),
        "learning_rate": float(settings.get("learning_rate", 1e-3)),
        "seed": seed,
        "device": str(settings.get("device", "cpu")),
    }
    baselines = {
        "resnet_clf": ResNetClassifier(**common),
        "mobilenet_clf": MobileNetClassifier(**common),
        "ocr_rules": OCRRulesBaseline(),
        "proposed": ProposedBaseline(str(settings.get("document_type", "unknown"))),
    }
    del manifest_validation  # reserved for identical validation protocol reporting
    results: dict[str, dict[str, float]] = {}
    for name, baseline in baselines.items():
        baseline.fit(train_records)
        probabilities = baseline.predict_proba(images)
        accuracy = float(np.mean((probabilities >= 0.5) == targets)) if targets.size else 0.0
        results[name] = {
            "accuracy": accuracy,
            "model_size_mb": baseline.model_size_mb,
            "inference_time_ms": baseline.inference_time_ms,
        }
    return results


def _build_protocol_manifest(args: argparse.Namespace) -> Path:
    """Materialize one of the supported leakage-safe split protocols."""
    records = read_manifest(args.manifest)
    output = Path(args.output).with_suffix(".split.csv")
    if args.protocol == "random_stratified":
        random_stratified(records, output, seed=args.seed)
    elif args.protocol == "leave_document_type_out":
        leave_document_type_out(records, output, args.held_out)
    elif args.protocol == "leave_attack_out":
        leave_attack_out(records, output, args.held_out)
    else:
        synthetic_train_real_test(records, output)
    return output


def main() -> None:
    """Parse manifests, train baselines, and write a comparison JSON/CSV."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument(
        "--protocol",
        default="random_stratified",
        choices=(
            "random_stratified",
            "leave_document_type_out",
            "leave_attack_out",
            "synthetic_train_real_test",
        ),
    )
    parser.add_argument("--held-out", default="")
    parser.add_argument("--output", type=Path, default=Path("results/baselines"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()
    if args.train is None or args.test is None:
        if args.manifest is None:
            parser.error("--manifest is required when --train and --test are not supplied")
        split = _build_protocol_manifest(args)
        rows = read_manifest(split)
        train_rows = [row for row in rows if row.split == "train"]
        test_rows = [row for row in rows if row.split == "test"]
        train_path = split.with_name(split.stem + "_train.csv")
        test_path = split.with_name(split.stem + "_test.csv")
        from docscreen.data.manifest import write_manifest

        write_manifest(train_rows, train_path)
        write_manifest(test_rows, test_path)
        args.train, args.test = train_path, test_path
    config_data = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    settings = dict(config_data.get("baselines", {}))
    settings["seed"] = args.seed
    results = train_and_evaluate(
        args.train, args.validation or args.train, args.test, config=settings
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    with args.output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["baseline", *next(iter(results.values()))])
        writer.writeheader()
        for name, values in results.items():
            writer.writerow({"baseline": name, **values})


if __name__ == "__main__":
    main()
