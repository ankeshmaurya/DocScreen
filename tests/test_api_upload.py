"""End-to-end HTTP upload smoke test for the FastAPI prototype."""

import io

import cv2
import numpy as np
import pytest


def test_screen_upload_returns_report_and_overlay() -> None:
    fastapi = pytest.importorskip("fastapi")
    del fastapi
    from fastapi.testclient import TestClient

    try:
        from docscreen.api.main import app
    except TypeError as error:
        pytest.skip(f"incompatible local FastAPI/Starlette installation: {error}")

    success, encoded = cv2.imencode(".png", np.full((64, 96, 3), 128, dtype=np.uint8))
    assert success
    with TestClient(app) as client:
        response = client.post(
            "/screen",
            files={"image": ("document.png", io.BytesIO(encoded.tobytes()), "image/png")},
            data={"document_type": "pan"},
        )
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["risk_score"] <= 1
    assert body["verdict"]
    assert body["overlay"].startswith("data:image/png;base64,")


def test_screen_upload_rejects_unsupported_type() -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    try:
        from docscreen.api.main import app
    except TypeError as error:
        pytest.skip(f"incompatible local FastAPI/Starlette installation: {error}")

    with TestClient(app) as client:
        response = client.post(
            "/screen",
            files={"image": ("document.txt", io.BytesIO(b"not an image"), "text/plain")},
        )
    assert response.status_code == 415
