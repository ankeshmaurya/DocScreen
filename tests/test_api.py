"""Tests for API service validation and response serialization."""

import numpy as np
import pytest

from docscreen.api.service import screen_payload


def test_screen_payload_returns_review_response() -> None:
    response = screen_payload(
        {
            "image": np.full((8, 16, 3), 128, dtype=np.uint8).tolist(),
            "document_type": "pan",
            "text": "ABCDE1234F",
        }
    )
    assert 0 <= response["risk"] <= 1
    assert response["disclaimer"]
    assert len(response["modules"]) == 8


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({}, "image is required"),
        ({"image": []}, "non-empty"),
        ({"image": [[1]], "document_type": "visa"}, "unsupported"),
    ],
)
def test_screen_payload_rejects_invalid_input(payload: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        screen_payload(payload)
