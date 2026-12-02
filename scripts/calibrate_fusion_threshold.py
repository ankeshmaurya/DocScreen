"""Choose the verdict thresholds from validation documents and report test-set rates.

The review threshold is set at the 90th percentile of fused risk on GENUINE validation
documents (about 10% false alarms). The reject threshold is the 99th percentile of that
same distribution, floored at 0.7. Test documents (disjoint seeds) are then used only to
report how that choice behaves.

Limitation: this runs without OCR (OCR was not available when calibrating). Thresholds
should be recalibrated if OCR is later enabled, because it adds evidence.
"""

import csv
import json
import logging
from pathlib import Path

import numpy as np

from docscreen.core.screening import screen_document
from docscreen.data.synthetic_dataset import ATTACKS, build_sample

logging.getLogger("docscreen").setLevel(logging.ERROR)
ROOT = Path(__file__).resolve().parents[1]


def run(seeds):
    rows = []
    for seed in seeds:
        for attack in (None, *ATTACKS):
            sample = build_sample(seed, attack)
            report = screen_document(sample.image, document_type=sample.doc_type, ocr_engine=None)
            rows.append((sample.attack, float(report.risk_score), report.verdict.value))
    return rows


def main() -> None:
    val = run(range(50000, 50048))
    genuine = np.array([r[1] for r in val if r[0] == "none"])
    review = float(np.clip(np.quantile(genuine, 0.90), 0.2, 0.5))
    reject = float(max(0.7, np.quantile(genuine, 0.99)))
    (ROOT / "configs" / "fusion_calibration.json").write_text(
        json.dumps(
            {
                "review_risk": round(review, 3),
                "reject_risk": round(reject, 3),
                "chosen_on": "48 synthetic validation documents (seeds 50000-50047), genuine risk distribution",
                "ocr_available_when_calibrated": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    test = run(range(80000, 80080))
    out = []
    for scope in ("none", *ATTACKS):
        risks = np.array([r[1] for r in test if r[0] == scope])
        out.append(
            {
                "scope": "genuine documents" if scope == "none" else scope,
                "n": len(risks),
                "flagged_for_review_or_worse": float((risks >= review).mean()),
                "mean_fused_risk": float(risks.mean()),
                "meaning": "false-positive rate" if scope == "none" else "true-positive rate",
            }
        )
    path = ROOT / "results" / "patch_forensics" / "comparison_fused_pipeline_operating_point.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    print(f"review_risk={review:.3f} reject_risk={reject:.3f}")
    for row in out:
        print(f"{row['scope']:18s} n={row['n']:3d} flagged={row['flagged_for_review_or_worse']:.3f} mean_risk={row['mean_fused_risk']:.3f}")


if __name__ == "__main__":
    main()
