"""Recalibrate the shipped patch detector and measure its real operating point.

Fits class-balanced Platt scaling on validation documents (seeds disjoint from training
and test), writes it to weights/patch_forensics/meta.json, then reports false-positive
and true-positive rates on the held-out test documents at the calibrated 0.5 threshold.
"""

import csv
import json
import logging
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from docscreen.data.synthetic_dataset import ATTACKS
from docscreen.forensics.patch_model import DEFAULT_MODEL_DIR, image_score_from_grid
from scripts.train_patch_forensics import collect

logging.getLogger("docscreen").setLevel(logging.ERROR)


def raw_scores(booster, items):
    return np.array([image_score_from_grid(booster.predict(i["features"])) for i in items])


def main() -> None:
    import lightgbm as lgb

    booster = lgb.Booster(model_file=str(DEFAULT_MODEL_DIR / "model.txt"))
    rng = np.random.default_rng(42)
    val = collect(range(50000, 50048), 1.0, train=False, baselines=False, rng=rng)
    test = collect(range(80000, 80080), 1.0, train=False, baselines=False, rng=rng)
    vx = raw_scores(booster, val)
    vy = np.array([0 if i["attack"] == "none" else 1 for i in val])
    model = LogisticRegression(C=100.0, class_weight="balanced").fit(vx[:, None], vy)
    a, b = float(model.coef_[0][0]), float(model.intercept_[0])
    calibrate = lambda raw: 1 / (1 + np.exp(-(a * raw + b)))  # noqa: E731
    tx = raw_scores(booster, test)
    attacks = np.array([i["attack"] for i in test])
    genuine = calibrate(tx[attacks == "none"])
    rows = [{
        "scope": "genuine documents",
        "n": int((attacks == "none").sum()),
        "flagged_at_0.5": float((genuine >= 0.5).mean()),
        "meaning": "false-positive rate at the calibrated 0.5 threshold",
    }]
    for attack in ATTACKS:
        scores = calibrate(tx[attacks == attack])
        rows.append({
            "scope": attack,
            "n": int((attacks == attack).sum()),
            "flagged_at_0.5": float((scores >= 0.5).mean()),
            "meaning": "true-positive rate at the calibrated 0.5 threshold",
        })
    meta_path = DEFAULT_MODEL_DIR / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.update(platt_a=a, platt_b=b, calibration="class-balanced Platt on validation documents")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    out = Path("results/patch_forensics/comparison_operating_point_at_0.5.csv")
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"platt a={a:.2f} b={b:.2f}")
    for row in rows:
        print(f"{row['scope']:20s} n={row['n']:3d} flagged@0.5={row['flagged_at_0.5']:.3f}")


if __name__ == "__main__":
    main()
