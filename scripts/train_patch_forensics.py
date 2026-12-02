"""Train and evaluate the learned patch forensic detector on synthetic documents.

Produces the detector weights (weights/patch_forensics/) and real experiment results
(results/patch_forensics/): in-distribution accuracy, leave-one-attack-out (unseen
manipulation), leave-one-document-type-out (unseen document layout), a capture-shift
stress test, and comparison against the classical and legacy forensic baselines.

All data is synthetic. Results describe synthetic-document performance only; they do
not establish accuracy on real photographed identity documents.

Usage:
    python scripts/train_patch_forensics.py            # full run (about 10-20 minutes on CPU)
    python scripts/train_patch_forensics.py --quick    # small smoke run
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from docscreen.data.synthetic_dataset import ATTACKS, build_sample, doc_type_for
from docscreen.data.synthetic_docs import DOC_TYPES
from docscreen.forensics.analysis import analyze_forensics
from docscreen.forensics.classical import analyze_classical
from docscreen.forensics.patch_model import (
    extract_features,
    feature_names,
    grid_labels,
    image_score_from_grid,
)

logging.getLogger("docscreen").setLevel(logging.ERROR)
ROOT = Path(__file__).resolve().parents[1]
POS_FRACTION = 0.25
THRESHOLD = 0.5


def collect(seeds, strength, *, train: bool, baselines: bool, rng) -> list[dict]:
    """Generate genuine and tampered samples and extract their features."""
    items = []
    for seed in seeds:
        for attack in (None, *ATTACKS):
            sample = build_sample(int(seed), attack, capture_strength=strength)
            features, grid_shape, work_shape = extract_features(sample.image)
            frac = grid_labels(sample.mask, work_shape)
            item = {
                "attack": sample.attack,
                "doc_type": sample.doc_type,
                "seed": int(seed),
                "labels": frac.astype(np.float32),
                "grid": grid_shape,
            }
            if train:
                positive = np.flatnonzero(frac >= POS_FRACTION)
                negative = np.flatnonzero(frac == 0)
                keep_neg = rng.choice(negative, size=min(len(negative), 160), replace=False)
                keep_pos = rng.choice(positive, size=min(len(positive), 160), replace=False) if len(positive) else positive
                index = np.concatenate([keep_pos, keep_neg]).astype(int)
                item["features"] = features[index]
                item["labels"] = frac[index]
            else:
                item["features"] = features
            if baselines:
                item["classical"] = float(analyze_classical(sample.image).score or 0.0)
                item["legacy"] = float(analyze_forensics(sample.image).score or 0.0)
            items.append(item)
    return items


def stack_train(items, exclude_attack=None, exclude_doc_type=None):
    """Stack patch rows, dropping held-out attacks or document types."""
    rows, labels = [], []
    for item in items:
        if exclude_attack and item["attack"] == exclude_attack:
            continue
        if exclude_doc_type and item["doc_type"] == exclude_doc_type:
            continue
        keep = (item["labels"] >= POS_FRACTION) | (item["labels"] == 0)
        rows.append(item["features"][keep])
        labels.append((item["labels"][keep] >= POS_FRACTION).astype(np.float32))
    return np.concatenate(rows), np.concatenate(labels)


def fit_booster(train_items, val_items, *, exclude_attack=None, exclude_doc_type=None, rounds=250):
    """Train a LightGBM patch classifier."""
    import lightgbm as lgb

    x, y = stack_train(train_items, exclude_attack, exclude_doc_type)
    vx, vy = stack_train(val_items, exclude_attack, exclude_doc_type)
    if len(vx) > 60000:
        pick = np.random.default_rng(0).choice(len(vx), 60000, replace=False)
        vx, vy = vx[pick], vy[pick]
    params = {
        "objective": "binary",
        "learning_rate": 0.08,
        "num_leaves": 48,
        "min_data_in_leaf": 60,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "verbose": -1,
        "seed": 42,
        "num_threads": 0,
    }
    return lgb.train(
        params,
        lgb.Dataset(x, y),
        num_boost_round=rounds,
        valid_sets=[lgb.Dataset(vx, vy)],
        callbacks=[lgb.early_stopping(25, verbose=False)],
    )


def score_items(booster, items):
    """Raw image score and patch probabilities for every item."""
    for item in items:
        probabilities = booster.predict(item["features"])
        item["prob"] = probabilities
        item["raw"] = image_score_from_grid(probabilities, item["grid"])


def fit_platt(val_items, exclude_attack=None):
    """Fit class-balanced Platt scaling (validation is mostly tampered images)."""
    x, y = [], []
    for item in val_items:
        if exclude_attack and item["attack"] == exclude_attack:
            continue
        x.append(item["raw"])
        y.append(0 if item["attack"] == "none" else 1)
    model = LogisticRegression(C=100.0, class_weight="balanced").fit(np.array(x)[:, None], y)
    return float(model.coef_[0][0]), float(model.intercept_[0])


def bootstrap_auc(neg, pos, rng, rounds=300):
    """95% bootstrap interval for image-level AUROC."""
    values = []
    for _ in range(rounds):
        n = rng.choice(neg, len(neg))
        p = rng.choice(pos, len(pos))
        values.append(roc_auc_score([0] * len(n) + [1] * len(p), np.concatenate([n, p])))
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def evaluate(test_items, attacks, *, fpr_threshold, platt, rng, doc_type=None):
    """Image-level and pixel-level metrics for the given tampered attacks."""
    genuine = [i for i in test_items if i["attack"] == "none" and (doc_type is None or i["doc_type"] == doc_type)]
    tampered = [i for i in test_items if i["attack"] in attacks and (doc_type is None or i["doc_type"] == doc_type)]
    neg = np.array([i["raw"] for i in genuine])
    pos = np.array([i["raw"] for i in tampered])
    auc = float(roc_auc_score([0] * len(neg) + [1] * len(pos), np.concatenate([neg, pos])))
    low, high = bootstrap_auc(neg, pos, rng)
    calibrated = lambda raw: 1 / (1 + np.exp(-(platt[0] * raw + platt[1])))  # noqa: E731
    pixel_scores, pixel_labels, hits, ious = [], [], [], []
    for item in tampered:
        keep = (item["labels"] >= POS_FRACTION) | (item["labels"] == 0)
        pixel_scores.append(item["prob"][keep])
        pixel_labels.append((item["labels"][keep] >= POS_FRACTION).astype(int))
        hits.append(bool(item["labels"][int(np.argmax(item["prob"]))] >= POS_FRACTION))
        pred = item["prob"] >= THRESHOLD
        truth = item["labels"] >= POS_FRACTION
        union = (pred | truth).sum()
        ious.append(float((pred & truth).sum() / union) if union else 0.0)
    labels = np.concatenate(pixel_labels)
    return {
        "n_genuine": len(genuine),
        "n_tampered": len(tampered),
        "image_auroc": auc,
        "auroc_ci_low": low,
        "auroc_ci_high": high,
        "tpr_at_5pct_fpr": float((pos > fpr_threshold).mean()),
        "fpr_at_5pct_threshold": float((neg > fpr_threshold).mean()),
        "fpr_at_calibrated_0.5": float((calibrated(neg) >= 0.5).mean()),
        "tpr_at_calibrated_0.5": float((calibrated(pos) >= 0.5).mean()),
        "pixel_auroc": float(roc_auc_score(labels, np.concatenate(pixel_scores))) if labels.min() != labels.max() else None,
        "pointing_game": float(np.mean(hits)),
        "mean_iou_at_0.5": float(np.mean(ious)),
    }


def baseline_auc(items, key, attacks):
    """Image-level AUROC of a baseline score stored on each item."""
    neg = [i[key] for i in items if i["attack"] == "none"]
    pos = [i[key] for i in items if i["attack"] in attacks]
    return float(roc_auc_score([0] * len(neg) + [1] * len(pos), neg + pos))


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write a list of dictionaries as CSV."""
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Run the full train/evaluate workflow."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--cache", default=None, help="pickle file for collected features")
    parser.add_argument("--train-docs", type=int, default=200)
    parser.add_argument("--val-docs", type=int, default=48)
    parser.add_argument("--test-docs", type=int, default=80)
    parser.add_argument("--out", default=str(ROOT / "weights" / "patch_forensics"))
    parser.add_argument("--results", default=str(ROOT / "results" / "patch_forensics"))
    args = parser.parse_args()
    if args.quick:
        args.train_docs, args.val_docs, args.test_docs = 24, 12, 16
    rng = np.random.default_rng(42)
    start = time.time()
    # Disjoint document seeds guarantee no document appears in more than one split.
    train_seeds = range(1000, 1000 + args.train_docs)
    val_seeds = range(50000, 50000 + args.val_docs)
    test_seeds = range(80000, 80000 + args.test_docs)
    cache = Path(args.cache) if args.cache else None
    if cache and cache.exists():
        import pickle

        print(f"loading cached features from {cache}", flush=True)
        train, val, test, shift = pickle.loads(cache.read_bytes())
    else:
        print("collecting train...", flush=True)
        train = collect(train_seeds, 1.0, train=True, baselines=False, rng=rng)
        print(f"  done {time.time() - start:.0f}s; collecting val...", flush=True)
        val = collect(val_seeds, 1.0, train=False, baselines=False, rng=rng)
        print(f"  done {time.time() - start:.0f}s; collecting test...", flush=True)
        test = collect(test_seeds, 1.0, train=False, baselines=True, rng=rng)
        print(f"  done {time.time() - start:.0f}s; collecting capture-shift test...", flush=True)
        shift = collect(test_seeds, 2.0, train=False, baselines=True, rng=rng)
        print(f"  done {time.time() - start:.0f}s", flush=True)
        if cache:
            import pickle

            cache.write_bytes(pickle.dumps((train, val, test, shift), protocol=4))

    results_dir = Path(args.results)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def run(exclude_attack=None, exclude_doc_type=None):
        booster = fit_booster(train, val, exclude_attack=exclude_attack, exclude_doc_type=exclude_doc_type)
        for group in (val, test, shift):
            score_items(booster, group)
        platt = fit_platt(val, exclude_attack)
        genuine_val = [i["raw"] for i in val if i["attack"] == "none"]
        threshold = float(np.quantile(genuine_val, 0.95))
        return booster, platt, threshold

    print("training main model...", flush=True)
    booster, platt, threshold = run()
    main_rows, per_attack = [], []
    overall = evaluate(test, set(ATTACKS), fpr_threshold=threshold, platt=platt, rng=rng)
    overall["scope"] = "all attacks"
    main_rows.append(overall)
    for attack in ATTACKS:
        row = evaluate(test, {attack}, fpr_threshold=threshold, platt=platt, rng=rng)
        row["scope"] = attack
        row["baseline_classical_auroc"] = baseline_auc(test, "classical", {attack})
        row["baseline_legacy_auroc"] = baseline_auc(test, "legacy", {attack})
        per_attack.append(row)
    shift_row = evaluate(shift, set(ATTACKS), fpr_threshold=threshold, platt=platt, rng=rng)
    shift_row["scope"] = "capture shift (2x stronger blur, noise, JPEG, perspective)"
    shift_row["baseline_classical_auroc"] = baseline_auc(shift, "classical", set(ATTACKS))
    shift_row["baseline_legacy_auroc"] = baseline_auc(shift, "legacy", set(ATTACKS))
    overall["baseline_classical_auroc"] = baseline_auc(test, "classical", set(ATTACKS))
    overall["baseline_legacy_auroc"] = baseline_auc(test, "legacy", set(ATTACKS))

    # Save the deployable model (trained on all attacks and document types).
    booster.save_model(str(out_dir / "model.txt"))
    meta = {
        "platt_a": platt[0],
        "platt_b": platt[1],
        "region_threshold": THRESHOLD,
        "trained_on": (
            f"{args.train_docs} synthetic documents x 5 attacks (+genuine), "
            f"4 document types; seeds disjoint from validation and test"
        ),
        "training_group_ids": [f"synthetic-{seed}" for seed in train_seeds],
        "training_seeds": list(train_seeds),
        "seed": 42,
        "metrics": {"image_auroc_all_attacks": overall["image_auroc"], "pointing_game": overall["pointing_game"]},
        "feature_names": feature_names(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    loao = []
    for attack in ATTACKS:
        print(f"leave-one-attack-out: {attack}", flush=True)
        b, p, t = run(exclude_attack=attack)
        row = evaluate(test, {attack}, fpr_threshold=t, platt=p, rng=rng)
        in_dist = next(r for r in per_attack if r["scope"] == attack)
        row.update(
            held_out_attack=attack,
            in_distribution_auroc=in_dist["image_auroc"],
            auroc_drop=in_dist["image_auroc"] - row["image_auroc"],
        )
        loao.append(row)
    lodo = []
    for doc_type in DOC_TYPES:
        print(f"leave-one-document-type-out: {doc_type}", flush=True)
        b, p, t = run(exclude_doc_type=doc_type)
        row = evaluate(test, set(ATTACKS), fpr_threshold=t, platt=p, rng=rng, doc_type=doc_type)
        main_run, _, _ = booster, None, None
        in_dist = evaluate_in_dist = None
        row["held_out_doc_type"] = doc_type
        lodo.append(row)
    # In-distribution reference per document type (main model scores are stale after reruns).
    score_items(booster, test)
    for row in lodo:
        ref = evaluate(test, set(ATTACKS), fpr_threshold=threshold, platt=platt, rng=rng, doc_type=row["held_out_doc_type"])
        row["in_distribution_auroc"] = ref["image_auroc"]
        row["auroc_drop"] = ref["image_auroc"] - row["image_auroc"]

    write_csv(results_dir / "comparison_in_distribution_vs_baselines.csv", main_rows)
    write_csv(results_dir / "comparison_per_attack_vs_baselines.csv", per_attack)
    write_csv(results_dir / "unseen_attack_leave_one_out.csv", loao)
    write_csv(results_dir / "unseen_document_type_leave_one_out.csv", lodo)
    write_csv(results_dir / "domain_shift_synthetic_capture_stress_test.csv", [shift_row])
    write_csv(
        results_dir / "localization_pixel_pointing_iou.csv",
        [
            {
                "attack_type": row["scope"],
                "pixel_auroc": row["pixel_auroc"],
                "pointing_game": row["pointing_game"],
                "mean_iou_at_0.5": row["mean_iou_at_0.5"],
            }
            for row in per_attack
        ],
    )
    summary = {
        "generated_seconds": round(time.time() - start),
        "documents": {"train": args.train_docs, "val": args.val_docs, "test": args.test_docs},
        "data": "synthetic only; no real identity documents",
        "in_distribution": overall,
        "leave_one_attack_out": loao,
        "leave_one_doctype_out": lodo,
        "capture_shift": shift_row,
    }
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("generated_seconds", "documents")}, indent=2))
    print(f"in-distribution AUROC {overall['image_auroc']:.3f} (classical {overall['baseline_classical_auroc']:.3f}, legacy {overall['baseline_legacy_auroc']:.3f})")
    for row in loao:
        print(f"  unseen attack {row['held_out_attack']:13s} AUROC {row['image_auroc']:.3f} (in-dist {row['in_distribution_auroc']:.3f})")
    for row in lodo:
        print(f"  unseen doc    {row['held_out_doc_type']:16s} AUROC {row['image_auroc']:.3f} (in-dist {row['in_distribution_auroc']:.3f})")
    print(f"  capture shift AUROC {shift_row['image_auroc']:.3f}")


if __name__ == "__main__":
    main()
