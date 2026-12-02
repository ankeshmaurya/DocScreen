"""Train a configured fusion strategy from cached module outputs."""

import argparse
import pickle
from pathlib import Path

import numpy as np

from docscreen.fusion.calibration import ProbabilityCalibrator
from docscreen.fusion.features import feature_matrix
from docscreen.fusion.models import create_fusion_model


def train_cached(
    input_path: str | Path, output_path: str | Path, strategy: str, calibration: str = "platt"
) -> Path:
    """Fit fusion and calibration models from cached JSON rows."""
    import json

    payload = json.loads(Path(input_path).read_text(encoding="utf-8"))
    from docscreen.core.schemas import ModuleResult

    rows = []
    for row in payload["rows"]:
        rows.append(
            [
                ModuleResult(
                    item["name"],
                    item["score"],
                    item["confidence"],
                    item.get("available", True),
                    item.get("reasons", []),
                    heatmap=item.get("heatmap"),
                    details=item.get("details", {}),
                )
                for item in row
            ]
        )
    matrix, names = feature_matrix(rows)
    labels = np.asarray(payload["labels"], dtype=int)
    model = create_fusion_model(strategy)
    model.fit(matrix, labels)
    calibrator = ProbabilityCalibrator(calibration)
    calibrator.fit(model.predict_proba(matrix), labels)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        pickle.dump({"model": model, "calibrator": calibrator, "feature_names": names}, handle)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--strategy",
        choices=("weighted_average", "logistic_regression", "lightgbm"),
        default="weighted_average",
    )
    parser.add_argument("--calibration", choices=("platt", "isotonic"), default="platt")
    args = parser.parse_args()
    train_cached(args.input, args.output, args.strategy, args.calibration)


if __name__ == "__main__":
    main()
