"""Reviewer dashboard presentation helpers."""

from collections.abc import Mapping
from typing import Any


def risk_label(risk: float) -> str:
    """Convert a numeric score into a reviewer-friendly label."""
    if risk >= 0.7:
        return "High risk"
    if risk >= 0.4:
        return "Review recommended"
    return "Low risk"


def module_rows(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return stable evidence rows for a table component."""
    return [
        {
            "module": item["module"],
            "risk": round(float(item["risk"]), 3),
            "confidence": round(float(item["confidence"]), 3),
            "reasons": "; ".join(item.get("reasons", [])) or "No anomaly reason",
        }
        for item in result.get("modules", [])
    ]


def uploaded_image_to_array(uploaded_file: Any) -> Any:
    """Decode a Streamlit upload into an RGB NumPy array."""
    try:
        import numpy as np
        from PIL import Image
    except ImportError as error:
        raise RuntimeError("Install the 'ml' extra to decode uploaded images") from error
    with Image.open(uploaded_file) as image:
        return np.asarray(image.convert("RGB"))


def run_dashboard() -> None:
    """Render the interactive reviewer dashboard."""
    try:
        import streamlit as st
    except ImportError as error:  # pragma: no cover - optional application dependency
        raise RuntimeError("Install the 'ml' extra to run the Streamlit dashboard") from error

    from docscreen.api.service import screen_payload

    st.set_page_config(page_title="docscreen reviewer", layout="wide")
    st.title("docscreen")
    st.caption("AI-assisted identity-document screening for human review")
    st.warning("Screening assists a human reviewer and is not legal proof.")

    document_type = st.selectbox(
        "Document type",
        ("unknown", "aadhaar", "pan", "passport", "driving_licence"),
    )
    uploaded_file = st.file_uploader("Upload a document image", type=["png", "jpg", "jpeg"])
    text = st.text_area("OCR text (optional)", help="Paste OCR output for field validation.")
    if uploaded_file is None or not st.button("Screen document", type="primary"):
        return

    try:
        result = screen_payload(
            {
                "image": uploaded_image_to_array(uploaded_file),
                "document_type": document_type,
                "text": text,
            }
        )
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        st.error(f"Unable to screen document: {error}")
        return

    left, right = st.columns(2)
    left.metric("Risk score", f"{result['risk']:.2f}", risk_label(result["risk"]))
    right.metric("Confidence", f"{result['confidence']:.2f}")
    st.subheader("Reasons")
    for reason in result["reasons"] or ["No specific anomaly reason was produced"]:
        st.write(f"- {reason}")
    st.subheader("Evidence modules")
    st.dataframe(module_rows(result), use_container_width=True, hide_index=True)
