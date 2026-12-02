"""Endpoint coverage for the rich FastAPI screening contract."""

import io
from pathlib import Path

import pytest


@pytest.fixture
def client():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    try:
        from docscreen.api.main import app

        with TestClient(app) as value:
            yield value
    except TypeError as error:
        pytest.skip(f"incompatible local FastAPI/Starlette installation: {error}")


def _demo_bytes() -> bytes:
    return (Path("data/demo/genuine.png")).read_bytes()


def test_rich_screen_and_result_endpoints(client) -> None:
    response = client.post(
        "/api/screen",
        files={"image": ("genuine.png", io.BytesIO(_demo_bytes()), "image/png")},
        data={"document_type": "pan", "enabled_modules": "quality,ocr"},
    )
    assert response.status_code == 200
    body = response.json()
    assert set(body) >= {
        "id",
        "created_at",
        "risk_interval",
        "quality",
        "modules",
        "reasons",
        "regions",
        "layers",
        "fields",
        "timings_ms",
    }
    identifier = body["id"]
    by_name = {module["name"]: module for module in body["modules"]}
    assert {"quality", "ocr"} <= set(by_name)
    # Modules that were not selected must be reported as not run, never scored.
    for name, module in by_name.items():
        if name not in {"quality", "ocr"}:
            assert module["status"] == "not_run"
            assert module["score"] is None
    assert "evidence_coverage" in body
    result = client.get(f"/api/results/{identifier}")
    assert result.status_code == 200
    image = client.get(f"/api/results/{identifier}/image")
    assert image.status_code == 200
    assert image.headers["content-type"].startswith("image/png")
    layer = client.get(f"/api/results/{identifier}/layers/quality")
    assert layer.status_code == 200
    stream = client.get(f"/api/screen/stream?id={identifier}")
    assert stream.status_code == 200
    assert "preprocessing" in stream.text
    assert "fusion" in stream.text
    pdf = client.post(
        f"/api/results/{identifier}/report.pdf",
        json={"reviewer_decision": "escalate", "reviewer_note": "Needs a second look."},
    )
    assert pdf.status_code in {200, 503}
    if pdf.status_code == 200:
        assert pdf.content.startswith(b"%PDF")
    if pdf.status_code == 503:
        assert set(pdf.json()) >= {"code", "message", "how_to_fix"}


def test_demo_experiments_models_health_and_errors(client) -> None:
    assert client.get("/api/health").json()["status"] == "ok"
    samples = client.get("/api/demo-samples")
    assert samples.status_code == 200
    assert any(item["name"] == "genuine" for item in samples.json()["samples"])
    sample = client.get("/api/demo-samples/genuine")
    assert sample.status_code == 200
    models = client.get("/api/models")
    assert models.status_code == 200
    assert all({"size", "cpu_time", "limits"} <= item.keys() for item in models.json()["models"])
    assert all(
        "`" not in item["model"] + item["use"] + item["license"] + item["weights"]
        for item in models.json()["models"]
    )
    assert client.get("/api/experiments").status_code == 200
    assert client.get("/").status_code == 200
    missing = client.get("/api/results/not-a-result")
    assert missing.status_code == 404
    assert set(missing.json()) == {"code", "message", "how_to_fix"}
    unsupported = client.post(
        "/api/screen",
        files={"image": ("document.txt", io.BytesIO(b"bad"), "text/plain")},
    )
    assert unsupported.status_code == 415
    assert set(unsupported.json()) == {"code", "message", "how_to_fix"}


def test_models_page_uses_configured_results_dir_for_status(
    client, tmp_path, monkeypatch
) -> None:
    from docscreen.api import main

    monkeypatch.setattr(main, "RESULTS_DIR", tmp_path)
    (tmp_path / "pretrained_status.md").write_text(
        "# Status\n\n"
        "| Model | Status | CPU seconds/image | Peak process memory (MB) | Images | Reason |\n"
        "|---|---|---:|---:|---:|---|\n"
        "| trufor | weights missing | not run | 1.0 | 0/3 | local checkpoint missing |\n",
        encoding="utf-8",
    )

    response = client.get("/api/models")

    assert response.status_code == 200
    trufor = next(item for item in response.json()["models"] if item["model"] == "TruFor")
    assert trufor["status"] == "not run — weights missing: local checkpoint missing"
    assert "**" not in trufor["license"]


def test_experiment_table_redacts_absolute_checkout_paths(client, tmp_path, monkeypatch) -> None:
    import csv

    from docscreen.api import main

    monkeypatch.setattr(main, "RESULTS_DIR", tmp_path)
    path = tmp_path / "fusion_vs_single" / "protocols.csv"
    path.parent.mkdir(parents=True)
    checkout = str(Path(main.__file__).resolve().parents[2])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["protocol", "reason"])
        writer.writeheader()
        writer.writerow(
            {"protocol": "random", "reason": f"Missing: {checkout}\\data\\manifest.csv"}
        )

    response = client.get("/api/experiments")

    assert response.status_code == 200
    table = response.json()["tables"][0]
    assert checkout not in table["rows"][0]["reason"]
    assert ".\\data\\manifest.csv" in table["rows"][0]["reason"]


def test_claims_endpoint_returns_generated_results_or_not_run(
    client, tmp_path, monkeypatch
) -> None:
    import json

    from docscreen.api import main

    monkeypatch.setattr(main, "RESULTS_DIR", tmp_path)
    assert client.get("/api/claims").json() == {"status": "not yet run", "claims": []}
    payload = {"schema_version": 1, "claims": [{"id": "C1", "status": "supported"}]}
    (tmp_path / "claims.json").write_text(json.dumps(payload), encoding="utf-8")

    assert client.get("/api/claims").json() == payload
