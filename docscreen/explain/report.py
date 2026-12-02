"""JSON and HTML reports for human-review screening results."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

import numpy as np

from docscreen.core.schemas import ScreeningReport
from docscreen.explain.reasons import ranked_reasons


def report_json(report: ScreeningReport, output: str | Path | None = None) -> str:
    """Serialize a screening report to JSON, optionally writing it to disk."""
    payload = _json_safe(report.to_dict())
    payload["reasons"] = ranked_reasons(report.module_results) or list(report.reasons[:5])
    value = json.dumps(payload, indent=2, sort_keys=True)
    if output is not None:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value, encoding="utf-8")
    return value


def report_html(
    report: ScreeningReport,
    output: str | Path | None = None,
    *,
    overlay: np.ndarray | None = None,
) -> str:
    """Render a self-contained one-page HTML screening summary."""
    image_html = ""
    if overlay is not None:
        import cv2

        success, encoded = cv2.imencode(".png", np.asarray(overlay))
        if success:
            data = base64.b64encode(encoded).decode("ascii")
            image_html = f'<img alt="Evidence overlay" src="data:image/png;base64,{data}">'
    reasons = ranked_reasons(report.module_results) or list(report.reasons[:5])
    reason_html = "".join(f"<li>{html.escape(reason)}</li>" for reason in reasons)
    fallback = "<li>No specific anomaly reason was produced.</li>"
    module_html = "".join(
        (
            f"<li>{html.escape(item.name)}: {item.score:.3f}</li>"
            if item.score is not None
            else f"<li>{html.escape(item.name)}: Not checked "
            f"({html.escape(item.reasons[0] if item.reasons else item.evidence_status.value)})</li>"
        )
        for item in report.module_results
    )
    body = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>docscreen report</title>
<style>body{{font-family:Arial,sans-serif;max-width:900px;margin:2rem auto;color:#111}}
.summary{{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem}}
.metric{{border:1px solid #222;padding:.8rem}} img{{max-width:100%;border:1px solid #222}}
footer{{margin-top:2rem;border-top:1px solid #222;padding-top:.7rem;font-weight:bold}}</style>
</head><body><h1>Document screening report</h1>
<div class="summary"><div class="metric"><b>Verdict</b><br>{html.escape(report.verdict.value)}</div>
<div class="metric"><b>Risk score</b><br>{report.risk_score:.3f}</div>
<div class="metric"><b>Confidence</b><br>{report.confidence:.3f}</div>
<div class="metric"><b>Evidence coverage</b><br>{report.evidence_coverage:.0%}</div></div>
<p>Document type: {html.escape(report.doc_type.value)}</p>
{image_html}<h2>Reasons</h2><ol>{reason_html or fallback}</ol>
<h2>Module scores</h2><ul>{module_html}</ul>
<footer>Decision support only, not legal proof.</footer></body></html>"""
    if output is not None:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
    return body


def render_report(
    report: ScreeningReport,
    output: str | Path,
    *,
    original_image: np.ndarray | None = None,
    overlay: np.ndarray | None = None,
    reviewer_decision: str | None = None,
    reviewer_note: str | None = None,
    exported_at: str | None = None,
    risk_interval: tuple[float, float] | None = None,
) -> Path:
    """Render HTML by default, or a PDF when the output suffix is `.pdf`."""
    path = Path(output)
    if path.suffix.lower() != ".pdf":
        report_html(report, path, overlay=overlay)
        return path
    try:
        from matplotlib.backends.backend_pdf import PdfPages
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError("PDF reports require Matplotlib; use an .html output instead") from error
    lines = [
        f"Verdict: {report.verdict.value}",
        f"Risk score: {report.risk_score:.3f}",
        (
            f"Risk band: {risk_interval[0]:.3f}–{risk_interval[1]:.3f}"
            if risk_interval is not None
            else f"Risk band: {max(0.0, report.risk_score - 0.1):.3f}–{min(1.0, report.risk_score + 0.1):.3f}"
        ),
        f"Confidence: {report.confidence:.3f}",
        f"Evidence coverage: {report.evidence_coverage:.0%}",
        "",
        "Reasons:",
    ]
    lines.extend(
        f"- {reason}" for reason in (ranked_reasons(report.module_results) or report.reasons[:5])
    )
    lines.extend(
        [
            "",
            "Module scores:",
            *[
                (
                    f"- {item.name}: {item.score:.3f} "
                    f"(confidence {item.confidence:.3f})"
                    if item.score is not None
                    else f"- {item.name}: Not checked "
                    f"({item.reasons[0] if item.reasons else item.evidence_status.value})"
                )
                for item in report.module_results
            ],
            "",
            f"Reviewer decision: {reviewer_decision or 'Not recorded'}",
            f"Reviewer note: {reviewer_note or 'None'}",
            f"Exported at: {exported_at or 'Not recorded'}",
            "",
            "Decision support only, not legal proof.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(path) as pdf:
        summary = plt.figure(figsize=(8.27, 11.69), facecolor="white")
        summary_axis = summary.add_axes((0.08, 0.06, 0.84, 0.88))
        summary_axis.axis("off")
        summary_axis.text(0, 1, "\n".join(lines), va="top", fontsize=10)
        pdf.savefig(summary, facecolor="white")
        plt.close(summary)

        evidence = plt.figure(figsize=(8.27, 11.69), facecolor="white")
        if original_image is not None:
            image_axis = evidence.add_axes((0.08, 0.54, 0.84, 0.37))
            original = np.asarray(original_image)
            image_axis.imshow(original.mean(axis=2) if original.ndim == 3 else original, cmap="gray")
            image_axis.axis("off")
            image_axis.set_title("Original capture", fontsize=10)
        if overlay is not None:
            overlay_axis = evidence.add_axes((0.08, 0.08, 0.84, 0.37))
            values = np.asarray(overlay, dtype=float)
            if values.ndim == 3:
                values = values.mean(axis=2)
            overlay_axis.imshow(values, cmap="gray", vmin=0, vmax=1)
            if values.shape[0] > 1 and values.shape[1] > 1 and float(values.max()) > float(values.min()):
                overlay_axis.contour(values, levels=[0.35, 0.65], colors="black", linewidths=0.8)
            height, width = values.shape[:2]
            for index, region in enumerate([region for module in report.module_results for region in module.regions], start=1):
                x, y, w, h = region.x, region.y, region.w, region.h
                if max(x, y, w, h) <= 1:
                    x, y, w, h = x * width, y * height, w * width, h * height
                overlay_axis.add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor="black", linewidth=0.8))
                overlay_axis.text(x, y, str(index), color="black", fontsize=8, bbox={"facecolor": "white", "edgecolor": "black", "pad": 1})
            overlay_axis.axis("off")
            overlay_axis.set_title("Evidence overlay and numbered regions", fontsize=10)
        pdf.savefig(evidence, facecolor="white")
        plt.close(evidence)
    return path


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "value"):
        return value.value
    if hasattr(value, "__dict__") and not isinstance(value, (str, int, float, bool)):
        return _json_safe(vars(value))
    return value
