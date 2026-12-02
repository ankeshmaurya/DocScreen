import csv
import json
from pathlib import Path

from scripts.check_claims import generate_claims
from scripts.make_paper_numbers import generate_paper_numbers


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def test_claim_decisions_use_the_result_thresholds_and_write_numbers(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write_csv(
        results / "synthetic_to_real" / "synthetic_real_domain_metrics.csv",
        [
            "model",
            "evaluation_set",
            "breakdown",
            "n_cards",
            "n_genuine_cards",
            "n_forged_cards",
            "auroc",
            "auroc_ci_low",
            "auroc_ci_high",
            "fpr_at_operating_threshold",
            "synthetic_minus_real_auroc",
            "gap_ci_low",
            "gap_ci_high",
            "n_synthetic_cards",
            "n_real_capture_cards",
        ],
        [
            {
                "model": "patch-lightgbm",
                "evaluation_set": "real_capture_test",
                "breakdown": "overall",
                "n_cards": 40,
                "n_genuine_cards": 20,
                "n_forged_cards": 20,
                "auroc": 0.75,
                "auroc_ci_low": 0.61,
                "auroc_ci_high": 0.86,
                "fpr_at_operating_threshold": 0.10,
            },
            {
                "model": "patch-lightgbm",
                "evaluation_set": "synthetic_minus_real_capture",
                "breakdown": "domain_gap",
                "synthetic_minus_real_auroc": 0.08,
                "gap_ci_low": 0.04,
                "gap_ci_high": 0.14,
                "n_synthetic_cards": 50,
                "n_real_capture_cards": 40,
            },
        ],
    )
    _write_csv(
        results / "fusion_vs_single" / "comparisons.csv",
        [
            "protocol",
            "fusion_system",
            "best_single_system",
            "delta_auroc_fusion_minus_single",
            "delta_auroc_ci_low",
            "delta_auroc_ci_high",
            "sample_size_cards",
        ],
        [
            {
                "protocol": "random",
                "fusion_system": "fusion_logistic_regression",
                "best_single_system": "patch_forensics",
                "delta_auroc_fusion_minus_single": 0.10,
                "delta_auroc_ci_low": 0.02,
                "delta_auroc_ci_high": 0.18,
                "sample_size_cards": 40,
            }
        ],
    )
    _write_csv(
        results / "ai_edit_detection" / "ai_edit_detection_metrics.csv",
        [
            "protocol",
            "model",
            "evaluation_set",
            "auroc",
            "auroc_ci_low",
            "auroc_ci_high",
            "n_source_documents",
        ],
        [
            {
                "protocol": "unseen_generator_B",
                "model": "patch-rf-generator-A-plus-classical",
                "evaluation_set": "generator_B_test",
                "auroc": 0.71,
                "auroc_ci_low": 0.62,
                "auroc_ci_high": 0.82,
                "n_source_documents": 30,
            }
        ],
    )
    names = {
        "paddleocr": "paddleocr",
        "ppdoclayout": "ppdoclayout",
        "trufor": "trufor",
        "ngiml": "ngiml",
        "insightface_buffalo_l": "insightface_buffalo_l",
    }
    status_path = results / "pretrained_status.md"
    status_path.write_text(
        "# Verification\n\n"
        "| Model | Status | CPU seconds/image | Peak process memory (MB) | Images | Reason |\n"
        "|---|---|---:|---:|---:|---|\n"
        + "".join(
            f"| {name} | ok | 0.1 | 10 | 3/3 | — |\n"
            for name in names.values()
        ),
        encoding="utf-8",
    )
    _write_csv(
        results / "pretrained_benchmark" / "metrics.csv",
        [
            "model",
            "condition",
            "status",
            "n_images",
            "n_source_documents",
            "seconds_per_image",
            "model_size_mb",
            "image_auroc",
        ],
        [
            {
                "model": name,
                "condition": "real_capture",
                "status": "completed",
                "n_images": 10,
                "n_source_documents": 10,
                "seconds_per_image": 0.2,
                "model_size_mb": 12.5,
                "image_auroc": 0.7,
            }
            for name in (
                "paddleocr",
                "pp_doclayoutv3",
                "trufor",
                "ngiml",
                "insightface_buffalo_l",
            )
        ],
    )

    markdown = tmp_path / "docs" / "claims.md"
    claims_path = results / "claims.json"
    data = generate_claims(results, claims_path, markdown)
    by_id = {claim["id"]: claim for claim in data["claims"]}

    assert [by_id[key]["status"] for key in ("C1", "C2", "C3", "C4", "C5")] == [
        "supported",
        "supported",
        "supported",
        "supported",
        "supported",
    ]
    assert by_id["C1"]["numbers"]["genuine_capture_false_alarm_rate"] == 0.1
    assert all(model["status"] == "supported" for model in by_id["C5"]["models"])
    assert json.loads(claims_path.read_text(encoding="utf-8"))["schema_version"] == 1
    paper_numbers = generate_paper_numbers(results, tmp_path / "paper_numbers.md")
    paper_text = paper_numbers.read_text(encoding="utf-8")
    assert "0.750" in paper_text
    assert "0.040–0.140" in paper_text
    assert "0.020–0.180" in paper_text
    assert "0.620–0.820" in paper_text


def test_missing_result_file_cannot_be_reported_as_supported(tmp_path: Path) -> None:
    results = tmp_path / "results"
    markdown = tmp_path / "docs" / "claims.md"
    _write_csv(
        results / "ai_edit_detection" / "ai_edit_detection_metrics.csv",
        [
            "protocol",
            "model",
            "evaluation_set",
            "status",
            "auroc",
            "auroc_ci_low",
            "auroc_ci_high",
        ],
        [
            {
                "protocol": "unseen_generator_B",
                "model": "patch-rf-generator-A-plus-classical",
                "evaluation_set": "generator_B_test",
                "status": "not run",
                "auroc": 0.99,
                "auroc_ci_low": 0.98,
                "auroc_ci_high": 1.0,
            }
        ],
    )
    (results / "pretrained_status.md").write_text(
        "| Model | Status | CPU seconds/image | Peak process memory (MB) | Images | Reason |\n"
        "|---|---|---:|---:|---:|---|\n"
        "| paddleocr | weights missing | not run | 1 | 0/3 | no local model |\n",
        encoding="utf-8",
    )
    _write_csv(
        results / "pretrained_benchmark" / "metrics.csv",
        ["model", "condition", "status", "image_auroc"],
        [
            {
                "model": "paddleocr",
                "condition": "real_capture",
                "status": "not run",
                "image_auroc": 0.99,
            }
        ],
    )
    data = generate_claims(results, results / "claims.json", markdown)
    c1 = next(claim for claim in data["claims"] if claim["id"] == "C1")
    c1_block = markdown.read_text(encoding="utf-8").split("## C1:", 1)[1].split("## C2:", 1)[0]
    c4 = next(claim for claim in data["claims"] if claim["id"] == "C4")
    c5 = next(claim for claim in data["claims"] if claim["id"] == "C5")

    assert c1["status"] == "not yet run"
    assert "synthetic_real_domain_metrics.csv" in c1["files"][0]
    assert "**Status: supported.**" not in c1_block
    assert c4["status"] == "not yet run"
    assert c5["models"][0]["status"] == "not supported"
