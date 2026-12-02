"""Human-review explanation helpers."""

from docscreen.core.schemas import ScreeningResult


def summarize(result: ScreeningResult) -> str:
    """Render a concise, non-legal reviewer summary."""
    level = "high" if result.risk_score >= 0.7 else "medium" if result.risk_score >= 0.4 else "low"
    reasons = "; ".join(result.reasons) or "no specific anomaly reason was produced"
    return (
        f"{level} screening risk ({result.risk_score:.2f}, confidence {result.confidence:.2f}): "
        f"{reasons}."
    )
