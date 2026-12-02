"""CPU Streamlit reviewer interface for the working prototype."""

from __future__ import annotations

import numpy as np

from docscreen.core.screening import screen_document
from docscreen.explain.heatmap import render_overlay
from docscreen.explain.reasons import ranked_reasons


def _model_card() -> None:
    """Render the model limitations page."""
    import streamlit as st

    st.header("Model card")
    st.markdown(
        """
        **Intended use:** decision support for human reviewers screening identity
        documents. It is not an identity decision, legal proof, or a substitute
        for document-issuing authority verification.

        **Training and scope limits**
        - The prototype is trained and exercised mostly on synthetic manipulations.
        - Performance can drop on new cameras, lighting, document designs, and
          manipulation methods.
        - OCR, QR/MRZ, face, and metadata evidence can be unavailable or wrong.
        - Clean scans, unusual layouts, heavy glare, blur, screen recaptures, and
          unseen document types are known failure cases.
        - A low-confidence or poor-quality result requires human review or recapture.
        """
    )


def main() -> None:
    """Render the upload, progress, evidence, and reviewer guidance workflow."""
    import streamlit as st
    from PIL import Image

    st.set_page_config(page_title="docscreen reviewer", layout="wide")
    with st.sidebar:
        page = st.radio("Page", ("Screen a document", "Model card"))
    if page == "Model card":
        _model_card()
        return
    st.title("docscreen document screening")
    st.warning("Decision support only, not legal proof.")
    document = st.file_uploader("Upload identity document", type=["png", "jpg", "jpeg", "webp"])
    selfie = st.file_uploader("Optional reference selfie", type=["png", "jpg", "jpeg", "webp"])
    document_type = st.selectbox(
        "Document type", ("unknown", "aadhaar", "pan", "passport", "driving_licence")
    )
    if document is None:
        st.info("Upload a document image to begin.")
        return
    image = np.asarray(Image.open(document).convert("RGB"))
    reference = np.asarray(Image.open(selfie).convert("RGB")) if selfie else None
    with st.status("Running CPU screening pipeline...", expanded=True) as status:
        st.write("Assessing image quality and evidence modules...")
        report = screen_document(
            image,
            document_type=document_type,
            reference_selfie=reference,
        )
        overlay = render_overlay(image, report.module_results).image
        status.update(label="Screening complete", state="complete")
    left, right = st.columns(2)
    left.image(image, caption="Original", use_container_width=True)
    right.image(overlay, caption="Evidence heat-map overlay", use_container_width=True)
    metric_left, metric_middle, metric_right = st.columns(3)
    metric_left.metric("Risk score", f"{report.risk_score:.3f}")
    metric_middle.metric("Confidence", f"{report.confidence:.3f}")
    metric_right.metric("Verdict", report.verdict.value)
    st.caption(f"Evidence coverage: {report.evidence_coverage:.0%}")
    quality_failed = report.verdict.value == "RECAPTURE_NEEDED"
    if quality_failed:
        st.error(
            "Recapture needed. Use even lighting, avoid glare and screen reflections, "
            "hold the document flat, and capture the complete document at higher resolution."
        )
    elif report.verdict.value == "INSUFFICIENT_EVIDENCE":
        st.info(
            "Not enough evidence to judge. Add supporting evidence or provide a clearer capture. "
            "This is not a finding of manipulation."
        )
    st.subheader("Reasons")
    for reason in ranked_reasons(report.module_results) or report.reasons[:5]:
        st.write(f"- {reason}")
    with st.expander("Per-module scores"):
        st.json(
            {
                item.name: {
                    "score": item.score,
                    "confidence": item.confidence,
                    "available": item.available,
                    "status": item.evidence_status.value,
                    "reason": item.reasons[0] if item.score is None and item.reasons else None,
                }
                for item in report.module_results
            }
        )
    st.caption("Decision support only, not legal proof.")


if __name__ == "__main__":
    main()
