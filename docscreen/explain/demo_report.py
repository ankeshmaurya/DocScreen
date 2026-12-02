"""Single-page visual report for the CPU-only demo."""

from pathlib import Path

import cv2
import numpy as np

from docscreen.core.schemas import ScreeningReport


def _overlay(image: np.ndarray, heatmap: np.ndarray | None) -> np.ndarray:
    """Blend a heatmap with an RGB image."""
    output = image.copy()
    if heatmap is None:
        return output
    values = np.asarray(heatmap, dtype=np.float32)
    if values.size == 1:
        values = np.full(image.shape[:2], float(values.ravel()[0]), dtype=np.float32)
    values = cv2.resize(values, (image.shape[1], image.shape[0]))
    colour = cv2.applyColorMap(np.uint8(np.clip(values, 0, 1) * 255), cv2.COLORMAP_HOT)
    return cv2.addWeighted(output, 0.62, cv2.cvtColor(colour, cv2.COLOR_BGR2RGB), 0.38, 0)


def create_demo_report(
    original: np.ndarray,
    corrected: np.ndarray,
    report: ScreeningReport,
    output: str | Path,
) -> Path:
    """Write a clean black-and-white-friendly PNG evidence report."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError(
            "Matplotlib is required to create visual reports; install the 'demo' extra"
        ) from error
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure = plt.figure(figsize=(14, 8), facecolor="white")
    grid = figure.add_gridspec(2, 3, width_ratios=(1, 1, 1.15), height_ratios=(1, 1))
    axes = [
        figure.add_subplot(grid[0, 0]),
        figure.add_subplot(grid[0, 1]),
        figure.add_subplot(grid[1, 0]),
        figure.add_subplot(grid[1, 1]),
    ]
    axes[0].imshow(original)
    axes[0].set_title("Original")
    axes[1].imshow(corrected)
    axes[1].set_title("Perspective-corrected")
    overlay = _overlay(corrected, report.heatmap)
    axes[2].imshow(overlay)
    axes[2].set_title("Forensic heat-map overlay")
    axes[3].imshow(corrected)
    axes[3].set_title("Layout drift regions")
    for module in report.module_results:
        if module.name != "layout":
            continue
        for region in module.regions:
            axes[3].add_patch(
                plt.Rectangle(
                    (region.x, region.y),
                    region.w,
                    region.h,
                    fill=False,
                    linewidth=2,
                    edgecolor="black",
                )
            )
    for axis in axes:
        axis.axis("off")
    text_axis = figure.add_subplot(grid[:, 2])
    text_axis.axis("off")
    quality = report.quality_result.details.get("quality_result", {})
    lines = [
        f"Document type: {report.doc_type.value}",
        f"Verdict: {report.verdict.value}",
        f"Risk score: {report.risk_score:.3f}",
        f"Confidence: {report.confidence:.3f}",
        "",
        "Quality metrics",
        f"  Blur: {quality.get('blur', 'n/a')}",
        f"  Glare: {quality.get('glare', 'n/a')}",
        "",
        "OCR fields",
    ]
    ocr = next((item for item in report.module_results if item.name == "ocr"), None)
    if ocr is not None and ocr.score is not None:
        fields = ocr.details.get("fields", {})
        lines.extend(
            f"  {key}: {value}"
            for key, value in fields.items()
            if key != "regions" and value is not None
        )
        lines.append("Failed validation rules")
        lines.extend(f"  {reason}" for reason in ocr.reasons or ["  None"])
    elif ocr is not None:
        lines.append("  OCR did not run, so no fields were read or validated")
    lines.extend(["", "Per-module evidence"])
    lines.extend(
        f"  {item.name}: {item.score:.3f}"
        if item.score is not None
        else f"  {item.name}: Not checked ({item.reasons[0] if item.reasons else item.evidence_status.value})"
        for item in report.module_results
    )
    lines.extend(["", "Top reasons"])
    lines.extend(f"  {index}. {reason}" for index, reason in enumerate(report.reasons[:5], 1))
    text_axis.text(
        0,
        0.98,
        "\n".join(lines),
        va="top",
        ha="left",
        family="DejaVu Sans",
        fontsize=9,
        color="black",
    )
    figure.text(
        0.5,
        0.015,
        "Decision support only, not legal proof.",
        ha="center",
        fontsize=9,
        color="black",
    )
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return output_path
