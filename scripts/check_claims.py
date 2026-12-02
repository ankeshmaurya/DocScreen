"""Evaluate paper claims using only files under results/."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "results"
DEFAULT_CLAIMS = DEFAULT_RESULTS / "claims.json"
DEFAULT_DOC = ROOT / "docs" / "claims.md"
REAL_METRICS = Path("synthetic_to_real") / "synthetic_real_domain_metrics.csv"
FUSION_COMPARISONS = Path("fusion_vs_single") / "comparisons.csv"
AI_EDIT_METRICS = Path("ai_edit_detection") / "ai_edit_detection_metrics.csv"
PRETRAINED_STATUS = Path("pretrained_status.md")
PRETRAINED_METRICS = Path("pretrained_benchmark") / "metrics.csv"

PRETRAINED_MODELS = {
    "PaddleOCR": {"paddleocr"},
    "PP-DocLayoutV3": {"ppdoclayout", "ppdoclayoutv3"},
    "TruFor": {"trufor"},
    "NGIML": {"ngiml"},
    "InsightFace buffalo_l": {"insightfacebuffalol", "insightface"},
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _number(row: dict[str, str], key: str) -> float | None:
    try:
        result = float(row[key])
    except (KeyError, TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _count(row: dict[str, str], key: str) -> int | None:
    value = _number(row, key)
    return int(value) if value is not None and value >= 0 else None


def _source(path: Path) -> str:
    return (Path("results") / path).as_posix()


def _row(
    rows: list[dict[str, str]], **criteria: str
) -> dict[str, str] | None:
    return next(
        (
            row
            for row in rows
            if all(row.get(key, "").strip() == value for key, value in criteria.items())
        ),
        None,
    )


def _claim(
    claim_id: str,
    title: str,
    status: str,
    rule: str,
    summary: str,
    files: list[str],
    numbers: dict[str, Any],
) -> dict[str, Any]:
    return {
        "id": claim_id,
        "title": title,
        "status": status,
        "rule": rule,
        "summary": summary,
        "files": files,
        "numbers": numbers,
    }


def _claim_c1(results: Path) -> dict[str, Any]:
    relative = REAL_METRICS
    path = results / relative
    row = _row(
        _read_csv(path),
        model="patch-lightgbm",
        evaluation_set="real_capture_test",
        breakdown="overall",
    )
    title = "Forged printed mock documents are detected"
    rule = (
        "Supported only with at least 40 physical real-capture test cards, AUROC "
        "95% CI lower bound > 0.60, and a reported genuine-capture false-alarm rate."
    )
    files = [_source(relative)]
    if row is None:
        return _claim(
            "C1", title, "not yet run", rule,
            "No real_capture_test overall metric row is available.", files, {},
        )

    numbers = {
        "physical_cards": _count(row, "n_cards"),
        "genuine_physical_cards": _count(row, "n_genuine_cards"),
        "forged_physical_cards": _count(row, "n_forged_cards"),
        "auroc": _number(row, "auroc"),
        "auroc_ci_low": _number(row, "auroc_ci_low"),
        "auroc_ci_high": _number(row, "auroc_ci_high"),
        "genuine_capture_false_alarm_rate": _number(
            row, "fpr_at_operating_threshold"
        ),
    }
    if any(numbers[key] is None for key in (
        "physical_cards",
        "genuine_physical_cards",
        "auroc",
        "auroc_ci_low",
        "auroc_ci_high",
        "genuine_capture_false_alarm_rate",
    )):
        status = "partly supported"
        summary = (
            "A real-capture metric row exists, but required sample, interval, or "
            "false-alarm evidence is incomplete."
        )
    elif numbers["physical_cards"] < 40:
        status = "partly supported"
        summary = (
            f"AUROC and genuine-capture false-alarm rate are reported, but the test "
            f"contains only {numbers['physical_cards']} physical cards; at least 40 are required."
        )
    elif numbers["auroc_ci_low"] > 0.60:
        status = "supported"
        summary = (
            "The AUROC lower confidence bound exceeds 0.60, the test includes at "
            "least 40 physical cards, and genuine-capture false alarms are reported."
        )
    else:
        status = "not supported"
        summary = (
            f"The AUROC lower confidence bound ({numbers['auroc_ci_low']:.3f}) does "
            "not exceed 0.60."
        )
    return _claim("C1", title, status, rule, summary, files, numbers)


def _claim_c2(results: Path) -> dict[str, Any]:
    relative = REAL_METRICS
    path = results / relative
    row = _row(
        _read_csv(path),
        model="patch-lightgbm",
        evaluation_set="synthetic_minus_real_capture",
        breakdown="domain_gap",
    )
    title = "Synthetic-to-real generalization"
    rule = (
        "Report the synthetic-minus-real AUROC gap and its 95% CI. Call it "
        "generalization only when the CI includes values below 0.05 AUROC."
    )
    files = [_source(relative)]
    if row is None:
        return _claim(
            "C2", title, "not yet run", rule,
            "No physical-card domain-gap row is available.", files, {},
        )
    numbers = {
        "synthetic_minus_real_auroc_gap": _number(row, "synthetic_minus_real_auroc"),
        "gap_ci_low": _number(row, "gap_ci_low"),
        "gap_ci_high": _number(row, "gap_ci_high"),
        "synthetic_test_cards": _count(row, "n_synthetic_cards"),
        "real_capture_test_cards": _count(row, "n_real_capture_cards"),
    }
    if any(numbers[key] is None for key in (
        "synthetic_minus_real_auroc_gap",
        "gap_ci_low",
        "gap_ci_high",
    )):
        status = "partly supported"
        summary = "A domain-gap row exists, but its estimate or confidence interval is incomplete."
    elif numbers["gap_ci_low"] < 0.05:
        status = "supported"
        summary = (
            f"The 95% CI ({numbers['gap_ci_low']:.3f}, {numbers['gap_ci_high']:.3f}) "
            "includes values below 0.05 AUROC."
        )
    else:
        status = "not supported"
        summary = (
            f"The 95% CI lower bound ({numbers['gap_ci_low']:.3f}) is not below "
            "0.05 AUROC."
        )
    return _claim("C2", title, status, rule, summary, files, numbers)


def _claim_c3(results: Path) -> dict[str, Any]:
    relative = FUSION_COMPARISONS
    rows = _read_csv(results / relative)
    row = _row(rows, protocol="random")
    title = "Fusion beats a single classifier"
    rule = (
        "Supported only when the random-split paired AUROC-difference 95% CI "
        "for fusion minus the best single system lies entirely above zero."
    )
    files = [_source(relative)]
    if row is None:
        status = "partly supported" if rows else "not yet run"
        summary = (
            "Comparison rows exist but no primary random-protocol comparison is available."
            if rows
            else "No paired fusion-versus-single comparison is available."
        )
        return _claim("C3", title, status, rule, summary, files, {})
    numbers = {
        "protocol": row.get("protocol"),
        "fusion_system": row.get("fusion_system") or None,
        "best_single_system": row.get("best_single_system") or None,
        "auroc_difference": _number(row, "delta_auroc_fusion_minus_single"),
        "difference_ci_low": _number(row, "delta_auroc_ci_low"),
        "difference_ci_high": _number(row, "delta_auroc_ci_high"),
        "physical_cards": _count(row, "sample_size_cards"),
    }
    if any(numbers[key] is None for key in (
        "auroc_difference",
        "difference_ci_low",
        "difference_ci_high",
    )):
        status = "partly supported"
        summary = "The primary comparison exists, but the paired AUROC interval is incomplete."
    elif numbers["difference_ci_low"] > 0:
        status = "supported"
        summary = (
            "The paired 95% CI for fusion minus the best single system excludes zero "
            "in fusion's favor."
        )
    else:
        status = "not supported"
        summary = (
            "The paired 95% CI does not establish a positive AUROC difference "
            "for fusion over the best single system."
        )
    return _claim("C3", title, status, rule, summary, files, numbers)


def _claim_c4(results: Path) -> dict[str, Any]:
    relative = AI_EDIT_METRICS
    row = _row(
        _read_csv(results / relative),
        protocol="unseen_generator_B",
        model="patch-rf-generator-A-plus-classical",
        evaluation_set="generator_B_test",
    )
    title = "AI-edited regions are detected"
    rule = (
        "Supported only on the unseen-generator test, with generator-A training "
        "and an AUROC 95% CI lower bound > 0.60."
    )
    files = [_source(relative)]
    if row is None:
        return _claim(
            "C4", title, "not yet run", rule,
            "No qualifying generator-B unseen-generator test row is available.", files, {},
        )
    if row.get("status") and row["status"].casefold() != "completed":
        return _claim(
            "C4",
            title,
            "not yet run",
            rule,
            f"The qualifying unseen-generator row is marked {row['status']!r}, not completed.",
            files,
            {},
        )
    numbers = {
        "auroc": _number(row, "auroc"),
        "auroc_ci_low": _number(row, "auroc_ci_low"),
        "auroc_ci_high": _number(row, "auroc_ci_high"),
        "source_documents": _count(row, "n_source_documents"),
    }
    if any(numbers[key] is None for key in ("auroc", "auroc_ci_low", "auroc_ci_high")):
        status = "partly supported"
        summary = (
            "The unseen-generator row exists, but its AUROC or confidence interval "
            "is incomplete."
        )
    elif numbers["auroc_ci_low"] > 0.60:
        status = "supported"
        summary = (
            f"The unseen-generator AUROC lower confidence bound "
            f"({numbers['auroc_ci_low']:.3f}) exceeds 0.60."
        )
    else:
        status = "not supported"
        summary = (
            f"The unseen-generator AUROC lower confidence bound "
            f"({numbers['auroc_ci_low']:.3f}) does not exceed 0.60."
        )
    return _claim("C4", title, status, rule, summary, files, numbers)


def _normalize_model(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def _verification_rows(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        return {}
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|") or line.startswith("| Model") or line.startswith("|---"):
            continue
        columns = [item.strip() for item in line.strip("|").split("|")]
        if len(columns) >= 6:
            found[_normalize_model(columns[0])] = {
                "status": columns[1].casefold(),
                "cpu_seconds_per_image": columns[2],
            }
    return found


def _benchmark_completed(row: dict[str, str]) -> bool:
    status = row.get("status")
    if status:
        return status.casefold() == "completed"
    return _number(row, "image_auroc") is not None


def _claim_c5(results: Path) -> dict[str, Any]:
    status_relative = PRETRAINED_STATUS
    benchmark_relative = PRETRAINED_METRICS
    verification = _verification_rows(results / status_relative)
    benchmark_rows = _read_csv(results / benchmark_relative)
    model_claims = []
    for name, aliases in PRETRAINED_MODELS.items():
        verification_row = next(
            (verification[alias] for alias in aliases if alias in verification), None
        )
        matches = [
            row
            for row in benchmark_rows
            if _normalize_model(row.get("model", "")) in aliases
        ]
        completed = [row for row in matches if _benchmark_completed(row)]
        if verification_row is None and not matches:
            status = "not yet run"
            summary = "Neither local verification nor benchmark evidence is available."
        elif verification_row is not None and verification_row["status"] != "ok":
            status = "not supported"
            summary = (
                f"Local verifier status is {verification_row['status']}; this model "
                "has not passed its required local smoke test."
            )
        elif verification_row is not None and completed:
            status = "supported"
            summary = "Local verification passed and at least one benchmark row completed."
        else:
            status = "partly supported"
            summary = (
                "Some evidence exists, but both successful local verification and a "
                "completed benchmark are required."
            )
        benchmark_conditions = sorted(
            {row.get("condition", "") for row in completed if row.get("condition")}
        )
        benchmark_example = completed[0] if completed else {}
        model_claims.append(
            {
                "model": name,
                "status": status,
                "summary": summary,
                "numbers": {
                    "verifier_status": (
                        verification_row["status"] if verification_row else None
                    ),
                    "cpu_seconds_per_image": (
                        verification_row["cpu_seconds_per_image"]
                        if verification_row
                        else None
                    ),
                    "benchmark_rows": len(matches),
                    "completed_benchmark_rows": len(completed),
                    "benchmark_conditions": ", ".join(benchmark_conditions) or None,
                    "benchmark_sample_images": (
                        _count(benchmark_example, "n_images")
                        if benchmark_example
                        else None
                    ),
                    "benchmark_model_size_mb": (
                        _number(benchmark_example, "model_size_mb")
                        if benchmark_example
                        else None
                    ),
                    "benchmark_seconds_per_image": (
                        _number(benchmark_example, "seconds_per_image")
                        if benchmark_example
                        else None
                    ),
                },
                "files": [_source(status_relative), _source(benchmark_relative)],
            }
        )
    statuses = [item["status"] for item in model_claims]
    if all(status == "supported" for status in statuses):
        overall_status = "supported"
    elif all(status == "not yet run" for status in statuses):
        overall_status = "not yet run"
    elif all(status == "not supported" for status in statuses):
        overall_status = "not supported"
    else:
        overall_status = "partly supported"
    return {
        **_claim(
            "C5",
            "Pretrained models are in use",
            overall_status,
            (
                "Per model, support requires verifier status `ok` and at least one "
                "completed benchmark row."
            ),
            (
                "Model status is evaluated individually; see each model's verification "
                "and benchmark evidence."
            ),
            [_source(status_relative), _source(benchmark_relative)],
            {
                "models_supported": sum(status == "supported" for status in statuses),
                "models_total": len(model_claims),
            },
        ),
        "models": model_claims,
    }


def evaluate_claims(results_dir: str | Path = DEFAULT_RESULTS) -> dict[str, Any]:
    """Evaluate C1-C5 from the supplied results directory without estimating missing values."""
    results = Path(results_dir)
    return {
        "schema_version": 1,
        "claims": [
            _claim_c1(results),
            _claim_c2(results),
            _claim_c3(results),
            _claim_c4(results),
            _claim_c5(results),
        ],
    }


def _format(value: Any) -> str:
    if value is None:
        return "not yet run"
    if isinstance(value, float):
        return f"{value:.3f}" if math.isfinite(value) else "not yet run"
    return str(value)


def render_markdown(data: dict[str, Any]) -> str:
    """Render the machine-evaluated claim decisions and their source values."""
    lines = [
        "# Research claims check",
        "",
        "Generated by `scripts/check_claims.py` from files under `results/`. "
        "Missing result files are never treated as evidence.",
        "",
    ]
    for claim in data["claims"]:
        lines += [
            f"## {claim['id']}: {claim['title']}",
            "",
            f"**Status: {claim['status']}.** {claim['summary']}",
            "",
            f"**Rule:** {claim['rule']}",
            "",
            "**Evidence files:** "
            + (", ".join(f"`{path}`" for path in claim["files"]) or "none"),
        ]
        if claim.get("numbers"):
            lines += ["", "**Numbers:**"]
            lines.extend(
                f"- {key.replace('_', ' ')}: {_format(value)}"
                for key, value in claim["numbers"].items()
            )
        if claim.get("models"):
            lines += [
                "",
                "| Model | Status | Evidence | Files |",
                "|---|---|---|---|",
            ]
            for model in claim["models"]:
                lines.append(
                    f"| {model['model']} | {model['status']} | {model['summary']} | "
                    f"{', '.join(f'`{path}`' for path in model['files'])} |"
                )
                lines.extend(
                    f"|  |  | {key.replace('_', ' ')}: {_format(value)} |  |"
                    for key, value in model["numbers"].items()
                )
        lines.append("")
    return "\n".join(lines)


def generate_claims(
    results_dir: str | Path = DEFAULT_RESULTS,
    claims_path: str | Path | None = None,
    docs_path: str | Path | None = None,
) -> dict[str, Any]:
    """Write the machine-readable claims and generated report."""
    results = Path(results_dir)
    json_path = Path(claims_path) if claims_path else results / "claims.json"
    markdown_path = Path(docs_path) if docs_path else ROOT / "docs" / "claims.md"
    data = evaluate_claims(results)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(data), encoding="utf-8")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--claims-json", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    data = generate_claims(args.results_dir, args.claims_json, args.markdown)
    for claim in data["claims"]:
        print(f"{claim['id']}: {claim['status']}")
    print(f"Wrote {args.claims_json or args.results_dir / 'claims.json'}")
    print(f"Wrote {args.markdown or DEFAULT_DOC}")


if __name__ == "__main__":
    main()
