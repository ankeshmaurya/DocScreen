"""Human-readable screening explanations."""

from docscreen.explain.demo_report import create_demo_report
from docscreen.explain.heatmap import HeatmapOverlay, merge_heatmaps, render_overlay
from docscreen.explain.metrics import (
    auroc,
    intersection_over_union,
    iou,
    pixel_auroc,
    pointing_game,
)
from docscreen.explain.reasons import ranked_reasons
from docscreen.explain.report import render_report, report_html, report_json
from docscreen.explain.summary import summarize

__all__ = [
    "HeatmapOverlay",
    "auroc",
    "create_demo_report",
    "intersection_over_union",
    "iou",
    "merge_heatmaps",
    "pixel_auroc",
    "pointing_game",
    "ranked_reasons",
    "render_overlay",
    "render_report",
    "report_html",
    "report_json",
    "summarize",
]
