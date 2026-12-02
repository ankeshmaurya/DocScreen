"""Tests for overlays, reasons, reports, and localization metrics."""

from pathlib import Path

import numpy as np

from docscreen.core.schemas import DocType, ModuleResult, Region, ScreeningReport, Verdict
from docscreen.explain import (
    intersection_over_union,
    merge_heatmaps,
    pixel_auroc,
    pointing_game,
    ranked_reasons,
    render_overlay,
    report_html,
    report_json,
)


def _report() -> ScreeningReport:
    quality = ModuleResult(
        "quality", 0.1, 0.9, details={"quality_result": {"blur": 0.1, "glare": 0.0}}
    )
    forensic = ModuleResult(
        "forensics",
        0.8,
        0.9,
        reasons=["document number check digit failed"],
        regions=[Region(2, 2, 3, 3, 0.8, "field")],
        heatmap=np.eye(8),
    )
    face = ModuleResult(
        "face",
        0.6,
        0.7,
        reasons=["photo region has a different noise pattern than the rest of the card"],
        regions=[Region(4, 4, 2, 2, 0.6, "photo")],
        heatmap=np.zeros((8, 8)),
    )
    return ScreeningReport(
        DocType.PAN, quality, [quality, forensic, face], 0.8, 0.8, Verdict.LIKELY_MANIPULATED
    )


def test_heatmap_merge_and_labelled_overlay() -> None:
    report = _report()
    image = np.full((8, 8, 3), 120, dtype=np.uint8)
    heatmap = merge_heatmaps(image, report.module_results)
    overlay = render_overlay(image, report.module_results)
    assert heatmap.shape == (8, 8)
    assert overlay.image.shape == image.shape
    assert overlay.regions


def test_reasons_are_ranked_and_capped() -> None:
    reasons = ranked_reasons(_report().module_results, limit=1)
    assert len(reasons) == 1
    assert "HIGH" in reasons[0]
    assert "forensics" in reasons[0]


def test_json_and_html_report_outputs(tmp_path: Path) -> None:
    report = _report()
    json_text = report_json(report, tmp_path / "report.json")
    html_text = report_html(report, tmp_path / "report.html")
    assert "LIKELY_MANIPULATED" in json_text
    assert "not legal proof" in html_text
    assert (tmp_path / "report.json").exists()
    assert (tmp_path / "report.html").exists()


def test_localization_metrics() -> None:
    heatmap = np.array([[0.1, 0.2], [0.9, 0.8]])
    mask = np.array([[0, 0], [1, 1]], dtype=np.uint8)
    assert pointing_game(heatmap, mask)
    assert intersection_over_union(heatmap, mask, threshold=0.5) == 1.0
    assert pixel_auroc(heatmap, mask) == 1.0
