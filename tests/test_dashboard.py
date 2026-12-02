"""Tests for dependency-light dashboard helpers."""

from docscreen.app.dashboard import module_rows, risk_label


def test_risk_label_thresholds() -> None:
    assert risk_label(0.2) == "Low risk"
    assert risk_label(0.5) == "Review recommended"
    assert risk_label(0.9) == "High risk"


def test_module_rows_are_table_ready() -> None:
    rows = module_rows(
        {
            "modules": [
                {"module": "quality", "risk": 0.12345, "confidence": 0.9, "reasons": ["blur"]}
            ]
        }
    )
    assert rows == [
        {
            "module": "quality",
            "risk": 0.123,
            "confidence": 0.9,
            "reasons": "blur",
        }
    ]
