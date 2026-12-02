"""FastAPI service for human-review document screening."""

from __future__ import annotations

import base64
import csv
import json
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np

try:
    from fastapi import Body, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
    from fastapi.exceptions import RequestValidationError
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
    from fastapi.staticfiles import StaticFiles
except ImportError as error:  # pragma: no cover
    raise RuntimeError("Install the 'ml' extra to run the FastAPI application") from error

from docscreen.api.models import ScreeningResponse
from docscreen.api.service import (
    build_screening_response,
    prepare_screening_image,
    run_screening,
    screen_payload,
)
from docscreen.api.storage import EphemeralStorage, StoredScreen
from docscreen.explain.report import render_report

MAX_UPLOAD_BYTES = int(os.environ.get("DOCSCREEN_MAX_UPLOAD_BYTES", 10 * 1024 * 1024))
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
EVIDENCE_MODULES = {
    "quality",
    "ocr",
    "forensics",
    "layout",
    "codes",
    "face",
    "metadata",
    "presentation",
    "trufor",
    "ngiml",
    "ppdoclayout",
}
FRONTEND_ORIGIN = os.environ.get("DOCSCREEN_FRONTEND_ORIGIN", "http://localhost:3000")
ALLOWED_ORIGINS = sorted(
    {
        FRONTEND_ORIGIN,
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    }
)
DEMO_DIR = Path(__file__).parents[2] / "data" / "demo"
RESULTS_DIR = Path(os.environ.get("DOCSCREEN_RESULTS_DIR", "results"))

app = FastAPI(title="docscreen", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
storage = EphemeralStorage(int(os.environ.get("DOCSCREEN_STORAGE_TTL_SECONDS", 1800)))
WEB_DIST = Path(__file__).parents[2] / "web" / "dist"


def _error(code: str, message: str, how_to_fix: str, status_code: int) -> HTTPException:
    return HTTPException(
        status_code=status_code,
        detail={"code": code, "message": message, "how_to_fix": how_to_fix},
    )


def _display_result_text(value: str) -> str:
    """Replace this checkout's absolute path with a portable relative marker."""
    root = str(Path(__file__).resolve().parents[2])
    roots = (root, root.replace("\\", "/"))
    for candidate in roots:
        value = re.sub(re.escape(candidate), ".", value, flags=re.IGNORECASE)
    return value


def _plain_model_text(value: str) -> str:
    """Render simple Markdown table cells as plain text in JSON clients."""
    return value.replace("**", "").replace("`", "").strip()


@app.exception_handler(HTTPException)
async def http_error(_: Request, error: HTTPException) -> JSONResponse:
    detail = error.detail
    if not isinstance(detail, dict):
        detail = {
            "code": "request_error",
            "message": str(detail),
            "how_to_fix": "Check the request.",
        }
    return JSONResponse(status_code=error.status_code, content=detail)


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, error: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "code": "invalid_request",
            "message": "The request did not match the API schema.",
            "how_to_fix": "Check required fields and their types.",
            "errors": error.errors(),
        },
    )


def _decode_upload(contents: bytes, content_type: str | None) -> np.ndarray:
    """Validate and decode an upload without retaining source metadata."""
    if len(contents) > MAX_UPLOAD_BYTES:
        raise _error(
            "file_too_large",
            f"uploaded image exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB",
            "Compress the image or upload a smaller document capture.",
            413,
        )
    if content_type not in ALLOWED_TYPES:
        raise _error(
            "unsupported_file_type",
            "only PNG, JPEG, and WebP images are supported",
            "Convert the document to PNG, JPEG, or WebP before uploading.",
            415,
        )
    image = cv2.imdecode(np.frombuffer(contents, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise _error(
            "invalid_image",
            "uploaded file is not a valid image",
            "Upload an intact PNG, JPEG, or WebP image.",
            422,
        )
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _overlay_data(value: Any) -> str:
    """Encode an RGB overlay as a legacy data URI."""
    array = np.asarray(value, dtype=np.uint8)
    success, encoded = cv2.imencode(".png", cv2.cvtColor(array, cv2.COLOR_RGB2BGR))
    if not success:
        raise _error(
            "overlay_failed", "failed to encode screening overlay", "Retry the screening.", 500
        )
    return "data:image/png;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "value"):
        return value.value
    return value


def _legacy_response(payload: dict[str, Any]) -> JSONResponse:
    overlay = payload.pop("overlay", None)
    if overlay is None:
        raise _error(
            "overlay_failed",
            "screening did not produce an overlay",
            "Retry the screening.",
            500,
        )
    payload["overlay"] = _overlay_data(overlay)
    return JSONResponse(_json_safe(payload))


def _create_screen(
    image: np.ndarray,
    *,
    document_type: str,
    reference_selfie: np.ndarray | None,
    enabled_modules: set[str] | None = None,
) -> ScreeningResponse:
    working_image = prepare_screening_image(image)
    identifier = uuid4().hex
    events: list[dict[str, object]] = []
    started = time.perf_counter()

    def progress(stage: str, status: str) -> None:
        events.append(
            {
                "stage": stage,
                "status": status,
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
            }
        )

    report = run_screening(
        working_image,
        document_type=document_type,
        reference_selfie=reference_selfie,
        quality_image=image,
        enabled_modules=enabled_modules,
        progress_callback=progress,
    )
    image_path = storage.create(identifier, working_image)
    layer_urls: dict[str, str] = {}
    overlay_paths: dict[str, Path] = {}
    for result in report.module_results:
        if result.heatmap is None:
            continue
        layer_path = storage.save_overlay(
            identifier,
            result.name,
            _transparent_layer(result.heatmap, working_image.shape[:2]),
        )
        overlay_paths[result.name] = layer_path
        layer_urls[result.name] = f"/api/results/{identifier}/layers/{result.name}"
    response = build_screening_response(
        report,
        image_shape=working_image.shape[:2],
        image_url=f"/api/results/{identifier}/image",
        layer_urls=layer_urls,
        identifier=identifier,
        created_at=datetime.now(UTC),
    )
    storage.add(
        StoredScreen(
            identifier,
            time.time(),
            time.time() + storage.ttl_seconds,
            image_path,
            overlay_paths,
            response,
            report,
            events,
        )
    )
    return response


def _transparent_layer(heatmap: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    values = np.asarray(heatmap, dtype=np.float32)
    values = np.squeeze(values)
    values = cv2.resize(values, (width, height), interpolation=cv2.INTER_LINEAR)
    values = np.clip(values, 0, 1)
    colour = cv2.applyColorMap((values * 255).astype(np.uint8), cv2.COLORMAP_JET)
    colour = cv2.cvtColor(colour, cv2.COLOR_BGR2BGRA)
    colour[:, :, 3] = (values * 190).astype(np.uint8)
    return colour


@app.get("/api/health")
@app.get("/health")
def health() -> dict[str, str]:
    """Report service readiness."""
    storage.cleanup()
    return {"status": "ok"}


@app.post("/api/screen", response_model=ScreeningResponse)
async def screen(
    image: UploadFile = File(...),  # noqa: B008
    reference_selfie: UploadFile | None = File(default=None),  # noqa: B008
    document_type: str = Form(default="unknown"),  # noqa: B008
    enabled_modules: str | None = Form(default=None),
) -> ScreeningResponse | JSONResponse:
    """Screen a document upload and return rich frontend evidence."""
    document = _decode_upload(await image.read(), image.content_type)
    selfie = None
    if reference_selfie is not None:
        selfie = _decode_upload(await reference_selfie.read(), reference_selfie.content_type)
    if document_type not in {"unknown", "aadhaar", "pan", "passport", "driving_licence"}:
        raise _error(
            "unsupported_document_type",
            f"unsupported document type: {document_type}",
            "Use unknown, aadhaar, pan, passport, or driving_licence.",
            422,
        )
    if image.filename and image.filename.lower().endswith((".svg", ".gif")):
        raise _error(
            "unsupported_file_type",
            "animated and vector images are not accepted",
            "Upload a static PNG, JPEG, or WebP image.",
            415,
        )
    selected_modules = (
        {name.strip() for name in enabled_modules.split(",") if name.strip()}
        if enabled_modules is not None
        else None
    )
    if selected_modules is not None and (
        not selected_modules or selected_modules - EVIDENCE_MODULES
    ):
        raise _error(
            "invalid_module_selection",
            "enabled_modules must contain one or more supported evidence module names",
            f"Choose from: {', '.join(sorted(EVIDENCE_MODULES))}.",
            422,
        )
    return _create_screen(
        document,
        document_type=document_type,
        reference_selfie=selfie,
        enabled_modules=selected_modules,
    )


@app.get("/api/screen/stream")
def screen_stream(identifier: str = Query(..., alias="id")) -> StreamingResponse:
    """Replay the actual pipeline stages recorded for an existing screening."""
    record = storage.get(identifier)
    if record is None:
        raise _error(
            "result_not_found", "screening result was not found", "Submit a new document.", 404
        )

    def events():
        for event in record.events:
            yield f"event: progress\ndata: {json.dumps(event)}\n\n"
        yield (
            "event: complete\n"
            f"data: {json.dumps({'id': identifier, 'status': 'completed'})}\n\n"
        )

    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/api/results/{identifier}", response_model=ScreeningResponse)
def result(identifier: str) -> ScreeningResponse:
    record = storage.get(identifier)
    if record is None:
        raise _error(
            "result_not_found", "screening result was not found", "Submit a new document.", 404
        )
    return record.response  # type: ignore[return-value]


@app.get("/api/results/{identifier}/image")
def result_image(identifier: str) -> FileResponse:
    record = storage.get(identifier)
    if record is None:
        raise _error(
            "result_not_found", "screening result was not found", "Submit a new document.", 404
        )
    return FileResponse(record.image_path, media_type="image/png")


@app.get("/api/results/{identifier}/layers/{module}")
def result_layer(identifier: str, module: str) -> FileResponse:
    record = storage.get(identifier)
    if record is None or module not in record.overlay_paths:
        raise _error(
            "layer_not_found",
            "heat-map layer was not found",
            "Request the screening again.",
            404,
        )
    return FileResponse(record.overlay_paths[module], media_type="image/png")


@app.get("/api/results/{identifier}/report.pdf")
def result_pdf(
    identifier: str,
    reviewer_decision: str | None = Query(default=None),
    reviewer_note: str | None = Query(default=None),
) -> FileResponse:
    return _result_pdf(identifier, reviewer_decision, reviewer_note)


@app.post("/api/results/{identifier}/report.pdf")
def result_pdf_with_review(
    identifier: str,
    review: dict[str, str | None] | None = Body(default=None),
) -> FileResponse:
    review = review or {}
    return _result_pdf(
        identifier,
        review.get("reviewer_decision"),
        review.get("reviewer_note"),
    )


def _result_pdf(
    identifier: str,
    reviewer_decision: str | None,
    reviewer_note: str | None,
) -> FileResponse:
    record = storage.get(identifier)
    if record is None:
        raise _error(
            "result_not_found", "screening result was not found", "Submit the document again.", 404
        )
    output = record.image_path.parent / "report.pdf"
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        decoded_original = cv2.imread(str(record.image_path), cv2.IMREAD_COLOR)
        original = (
            cv2.cvtColor(decoded_original, cv2.COLOR_BGR2RGB)
            if decoded_original is not None
            else np.zeros((32, 32, 3), dtype=np.uint8)
        )
        render_report(
            record.report,
            output,
            original_image=original,
            overlay=record.report.heatmap,
            reviewer_decision=reviewer_decision,
            reviewer_note=reviewer_note,
            exported_at=datetime.now(UTC).isoformat(),
            risk_interval=(
                max(0.0, record.response.risk_score - 0.1),
                min(1.0, record.response.risk_score + 0.1),
            ),
        )
    except RuntimeError as error:
        raise _error(
            "pdf_unavailable",
            str(error),
            "Install the demo/report dependencies or request JSON instead.",
            503,
        ) from error
    return FileResponse(output, media_type="application/pdf", filename=f"{identifier}.pdf")


@app.get("/api/demo-samples")
def demo_samples() -> dict[str, list[dict[str, str]]]:
    """List checked-in demo documents without exposing arbitrary filesystem paths."""
    samples = [
        {"name": path.stem, "url": f"/api/demo-samples/{path.stem}"}
        for path in sorted(DEMO_DIR.glob("*.png"))
        if not path.stem.endswith("_mask")
    ]
    return {"samples": samples}


@app.get("/api/demo-samples/{name}")
def demo_sample(name: str) -> FileResponse:
    safe_name = Path(name).stem
    path = DEMO_DIR / f"{safe_name}.png"
    if (
        Path(name).name != name
        or (Path(name).suffix and Path(name).suffix.lower() != ".png")
        or not path.is_file()
    ):
        raise _error(
            "demo_not_found",
            "demo sample was not found",
            "Choose a name from /api/demo-samples.",
            404,
        )
    return FileResponse(path, media_type="image/png")


@app.get("/api/experiments")
def experiments() -> dict[str, list[dict[str, object]]]:
    """Return CSV experiment tables for the research dashboard."""
    tables = []
    for path in sorted(RESULTS_DIR.rglob("*.csv")) if RESULTS_DIR.exists() else []:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            tables.append(
                {
                    "name": str(path.relative_to(RESULTS_DIR)),
                    "columns": reader.fieldnames or [],
                    "rows": [
                        {
                            key: _display_result_text(value) if isinstance(value, str) else value
                            for key, value in row.items()
                        }
                        for row in reader
                    ],
                }
            )
    return {"tables": tables}


@app.get("/api/claims")
def claims() -> dict[str, Any]:
    """Return generated research-claim statuses from the local results folder."""
    path = RESULTS_DIR / "claims.json"
    if not path.is_file():
        return {"status": "not yet run", "claims": []}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise _error(
            "claims_unavailable",
            f"Research claims could not be read: {error}",
            "Run scripts/check_claims.py to regenerate results/claims.json.",
            500,
        ) from error
    if not isinstance(payload, dict) or not isinstance(payload.get("claims"), list):
        raise _error(
            "claims_invalid",
            "Research claims have an invalid data shape.",
            "Run scripts/check_claims.py to regenerate results/claims.json.",
            500,
        )
    return payload


@app.get("/api/models")
def models() -> dict[str, list[dict[str, str]]]:
    """Return model cards parsed from MODELS.md."""
    path = Path(__file__).parents[2] / "MODELS.md"
    status_path = RESULTS_DIR / "pretrained_status.md"
    cards = []
    model_status: dict[str, tuple[str, str]] = {}
    if status_path.is_file():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if not line.startswith("|") or line.startswith("| Model") or line.startswith("|---"):
                continue
            columns = [item.strip() for item in line.strip("|").split("|")]
            if len(columns) >= 6:
                model_status[columns[0].lower()] = (
                    columns[1],
                    _display_result_text(columns[5].replace("\\|", "|")),
                )
    benchmark_stats: dict[str, dict[str, list[float]]] = {}
    benchmark_csv = RESULTS_DIR / "pretrained_benchmark" / "metrics.csv"
    if benchmark_csv.is_file():
        with benchmark_csv.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                name = row.get("model", "").strip().lower()
                if not name:
                    continue
                stats = benchmark_stats.setdefault(name, {"size": [], "seconds": []})
                for key, column in (("size", "model_size_mb"), ("seconds", "seconds_per_image")):
                    try:
                        value = float(row[column])
                    except (KeyError, TypeError, ValueError):
                        continue
                    if np.isfinite(value) and value >= 0:
                        stats[key].append(value)
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else []:
        if not line.startswith("|") or line.startswith("| Model") or line.startswith("|---"):
            continue
        columns = [item.strip() for item in line.strip("|").split("|")]
        if len(columns) == 4:
            model_name = _plain_model_text(columns[0])
            known_limits = {
                "PaddleOCR 3.x": "OCR quality varies on glare, blur, handwriting, and poorly aligned captures.",
                "PP-DocLayoutV3": "Secondary layout signal; template-layout output remains authoritative.",
                "TruFor": "Availability depends on separately licensed weights and the official repository.",
                "NGIML": "Checkpoint quality varies across unseen document and camera domains.",
                "InsightFace buffalo_l": "Requires a clear face and valid reference selfie; non-commercial research weights.",
            }
            card_limits = next(
                (limit for name, limit in known_limits.items() if name in model_name),
                "Optional pretrained evidence may be unavailable on CPU-only deployments.",
            )
            benchmark_key = next(
                (key for key in benchmark_stats if key in model_name.lower()),
                None,
            )
            stats = benchmark_stats.get(benchmark_key or "", {})
            measured_size = stats.get("size", [])
            measured_seconds = stats.get("seconds", [])
            cards.append(
                {
                    "model": model_name,
                    "use": _plain_model_text(columns[1]),
                    "license": _plain_model_text(columns[2]),
                    "weights": _plain_model_text(columns[3]),
                    "size": (
                        f"{max(measured_size):.2f} MB (measured checkpoint)"
                        if measured_size
                        else "Not recorded; benchmark weights are not present"
                    ),
                    "cpu_time": (
                        f"{sum(measured_seconds) / len(measured_seconds):.3f} seconds per image on CPU (mean)"
                        if measured_seconds
                        else "Not measured; run scripts/run_pretrained_benchmark.py"
                    ),
                    "limits": card_limits,
                    "status": _model_status_for_card(model_name, model_status),
                }
            )
    cards.append(
        {
            "model": "Trained U-Net",
            "use": "Image-level manipulation scoring and suspicious-region localization",
            "license": "Project model; verify training data and checkpoint terms",
            "weights": "Configured training checkpoint",
            "size": "Not recorded; benchmark weights are not present",
            "cpu_time": "Not measured; run scripts/run_pretrained_benchmark.py",
            "limits": "Performance depends on the training distribution and can degrade on unseen attacks or document types.",
            "status": "not run — no pretrained verification applies",
        }
    )
    return {"models": cards}


def _model_status_for_card(
    model_name: str, statuses: dict[str, tuple[str, str]]
) -> str:
    aliases = {
        "paddleocr": "paddleocr",
        "pp-doclayoutv3": "ppdoclayout",
        "trufor": "trufor",
        "ngiml": "ngiml",
        "insightface buffalo_l": "insightface_buffalo_l",
    }
    key = next(
        (value for label, value in aliases.items() if label in model_name.lower()),
        "",
    )
    if key not in statuses:
        return "not run — run scripts/verify_pretrained.py"
    status, reason = statuses[key]
    return status if status == "ok" else f"not run — {status}: {reason}"


@app.post("/screen")
@app.post("/api/legacy-screen")
async def legacy_screen(
    image: UploadFile = File(...),  # noqa: B008
    reference_selfie: UploadFile | None = File(default=None),  # noqa: B008
    document_type: str = Form(default="unknown"),  # noqa: B008
) -> JSONResponse:
    """Retain the original data-URI response for existing clients."""
    document = _decode_upload(await image.read(), image.content_type)
    selfie = (
        _decode_upload(await reference_selfie.read(), reference_selfie.content_type)
        if reference_selfie
        else None
    )
    payload = screen_payload(
        {"image": document, "document_type": document_type}, reference_selfie=selfie
    )
    return _legacy_response(payload)


if WEB_DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="web-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def frontend(full_path: str) -> FileResponse:
        """Serve the production SPA while leaving API routes above untouched."""
        requested = WEB_DIST / full_path
        if full_path and requested.is_file() and WEB_DIST in requested.parents:
            return FileResponse(requested)
        return FileResponse(WEB_DIST / "index.html")
