"""Run the visible CPU-only document screening demo."""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from docscreen.demo import run_demo_pipeline
from docscreen.explain.demo_report import create_demo_report
from docscreen.fusion.simple import module_scores
from docscreen.preprocessing import load_image


def _overlap(heatmap: np.ndarray | None, mask: np.ndarray) -> tuple[float, bool]:
    if heatmap is None:
        return 0.0, False
    values = cv2.resize(np.asarray(heatmap, dtype=np.float32), (mask.shape[1], mask.shape[0]))
    predicted = values >= np.quantile(values, 0.99)
    ground_truth = mask > 0
    intersection = np.logical_and(predicted, ground_truth).sum()
    union = np.logical_or(predicted, ground_truth).sum()
    peak = np.unravel_index(int(np.argmax(values)), values.shape)
    hit = bool(ground_truth[peak])
    return (float(intersection / union) if union else 0.0), hit


def run(root: Path) -> Path:
    """Process every demo image and write reports and summary CSV."""
    demo = root / "data" / "demo"
    if not (demo / "genuine.png").exists():
        from scripts.make_demo_samples import create_samples

        create_samples(root)
    report_dir = root / "results" / "demo"
    report_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for image_path in sorted(demo.glob("*.png")):
        if image_path.stem.endswith("_mask"):
            continue
        image = load_image(image_path)
        started = time.perf_counter()
        report, original, corrected, _ = run_demo_pipeline(image)
        runtime = (time.perf_counter() - started) * 1000
        report_path = report_dir / f"{image_path.stem}_report.png"
        create_demo_report(original, corrected, report, report_path)
        scores = module_scores(report)
        row = {
            "filename": image_path.name,
            "verdict": report.verdict.value,
            "risk_score": f"{report.risk_score:.6f}",
            "confidence": f"{report.confidence:.6f}",
            "per_module_scores": json.dumps(scores, sort_keys=True),
            "runtime_ms": f"{runtime:.3f}",
        }
        mask_path = demo / f"{image_path.stem}_mask.png"
        if mask_path.exists():
            iou, hit = _overlap(report.heatmap, cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE))
            print(f"PRELIMINARY localization {image_path.name}: IoU={iou:.4f}, pointing_hit={hit}")
        rows.append(row)
    summary = report_dir / "summary.csv"
    with summary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Summary written to {summary}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).parents[1])
    args = parser.parse_args()
    run(args.root)


if __name__ == "__main__":
    main()
