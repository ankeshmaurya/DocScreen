"""Document type classification from OCR text."""

import re

from docscreen.core.schemas import DocType


def classify_document_type(text: str) -> DocType:
    """Classify a document using weighted keyword and identifier cues."""
    value = text.upper()
    scores = {doc_type: 0 for doc_type in DocType}
    cues = {
        DocType.AADHAAR: (r"\bAADHAAR\b", r"\bUIDAI\b", r"\b[2-9]\d{3}\s?\d{4}\s?\d{4}\b"),
        DocType.PAN: (
            r"\bINCOME TAX\b",
            r"\bPERMANENT ACCOUNT NUMBER\b",
            r"\b[A-Z]{5}\d{4}[A-Z]\b",
        ),
        DocType.PASSPORT: (r"\bPASSPORT\b", r"\bREPUBLIC OF INDIA\b", r"\bP<[A-Z]{3}"),
        DocType.DRIVING_LICENCE: (r"\bDRIVING LICEN[CS]E\b", r"\bDL NO\b", r"\bTRANSPORT\b"),
    }
    for doc_type, patterns in cues.items():
        scores[doc_type] = sum(bool(re.search(pattern, value)) for pattern in patterns)
    best = max(scores, key=scores.get)
    return best if scores[best] else DocType.OTHER
