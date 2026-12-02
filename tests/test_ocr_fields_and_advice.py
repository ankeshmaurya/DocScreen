"""Tests for OCR field extraction on noisy input, upscaling, per-field checks, and API advice."""

import numpy as np

from docscreen.api.service import _fields, _recapture_advice
from docscreen.core.schemas import EvidenceStatus, ModuleResult, ScreeningReport, Verdict
from docscreen.ocr.engine import OCRDetection, OCRResult
from docscreen.ocr.fields import extract_fields
from docscreen.ocr.module import OCRModule
from docscreen.ocr.prepare import rescale_result, upscale_for_ocr
from docscreen.ocr.validators import field_checks, is_soft_failure, validate_fields


def _det(text: str, y: float, x: float = 10.0, confidence: float = 0.8) -> OCRDetection:
    return OCRDetection(text, confidence, ((x, y), (x + 80, y), (x + 80, y + 12), (x, y + 12)))


def _pan_detections() -> tuple[OCRDetection, ...]:
    return (
        _det("INCOME TAX DEPARTMENT", 5),
        _det("GOVT. OF INDIA", 5, 120),
        _det("D MANIKANDAN", 30),
        _det("DURAISAMY", 45),
        _det("16/07/1986", 60),
        _det("Permanent Account Number", 75),
        _det("BNZPI8250IF", 88),
        _det("Signature", 105),
    )


def test_unlabelled_pan_layout_is_read_by_position() -> None:
    detections = _pan_detections()
    fields = extract_fields(" ".join(d.text for d in detections), "pan", detections)
    assert fields.name == "D MANIKANDAN"
    assert fields.father_name == "DURAISAMY"
    assert fields.dob == "16/07/1986" and fields.yob == "1986"
    assert fields.document_number and len(fields.document_number) == 10


def test_name_does_not_swallow_the_next_label() -> None:
    text = "NAME: PRIYA KHAN DOB: 04/08/1968 GENDER: FEMALE AADHAAR 4475 0708 3044"
    fields = extract_fields(text, "aadhaar")
    assert fields.name == "PRIYA KHAN"
    assert fields.gender == "FEMALE"
    assert fields.document_number == "4475 0708 3044"


def test_father_name_label_is_not_mistaken_for_the_name() -> None:
    fields = extract_fields("FATHER NAME: MEERA KHAN NAME: ROHAN KHAN DOB: 01/10/1983", "pan")
    assert fields.name == "ROHAN KHAN" and fields.father_name == "MEERA KHAN"


def test_ocr_misreads_in_a_pan_number_are_corrected_by_position() -> None:
    fields = extract_fields("PERMANENT ACCOUNT NUMBER BNZP18250F", "pan")
    assert fields.document_number == "BNZPI8250F"


def test_name_initial_mismatch_is_advisory_not_a_failure() -> None:
    detections = _pan_detections()
    fields = extract_fields(" ".join(d.text for d in detections), "pan", detections)
    messages = validate_fields(fields)
    assert messages and all(is_soft_failure(message) for message in messages)
    rows = field_checks(fields)["document_number"]
    assert any(row["soft"] and not row["passed"] for row in rows)


def test_small_images_are_enlarged_and_boxes_map_back() -> None:
    image = np.zeros((120, 190, 3), np.uint8)
    prepared, scale = upscale_for_ocr(image)
    assert scale > 1 and max(prepared.shape[:2]) >= 700
    large, unit = upscale_for_ocr(np.zeros((1500, 2000, 3), np.uint8))
    assert unit == 1.0 and large.shape[:2] == (1500, 2000)
    result = OCRResult("A", 0.9, (_det("A", 40.0, 40.0),))
    restored = rescale_result(result, 4.0)
    assert restored.detections[0].box[0] == (10.0, 10.0)


class _FakeEngine:
    def __init__(self) -> None:
        self.seen_shape: tuple[int, ...] | None = None

    def read(self, image: np.ndarray) -> OCRResult:
        self.seen_shape = image.shape
        detections = _pan_detections()
        return OCRResult(" ".join(d.text for d in detections), 0.8, detections)


def test_ocr_module_enlarges_small_images_before_reading() -> None:
    engine = _FakeEngine()
    result = OCRModule(engine).run(np.zeros((120, 190, 3), np.uint8), {"document_type": "unknown"})
    assert engine.seen_shape is not None and max(engine.seen_shape[:2]) > 190
    assert result.details["document_type"] == "pan"
    assert "field_checks" in result.details
    assert result.score == 0.0  # the advisory initial mismatch must not count as a failure


def _report(ocr: ModuleResult) -> ScreeningReport:
    quality = ModuleResult("quality", 0.1, 1.0)
    return ScreeningReport(
        doc_type=__import__("docscreen.core.schemas", fromlist=["DocType"]).DocType.PAN,
        quality_result=quality,
        module_results=[quality, ocr],
        risk_score=0.2,
        confidence=0.5,
        verdict=Verdict.GENUINE_LIKELY,
        reasons=[],
        heatmap=None,
        timings={},
        evidence_coverage=0.5,
    )


def test_each_field_is_judged_only_by_its_own_rules() -> None:
    engine = _FakeEngine()
    ocr = OCRModule(engine).run(np.zeros((120, 190, 3), np.uint8), {})
    by_name = {field.name: field for field in _fields(_report(ocr))}
    assert by_name["dob"].status == "ok"
    assert by_name["name"].status == "ok"
    assert by_name["document_number"].status == "warning"  # advisory only
    assert by_name["gender"].status == "unchecked"
    assert "OCR did not run" not in by_name["gender"].checks[0].detail


def test_fields_say_ocr_did_not_run_when_it_did_not() -> None:
    not_run = ModuleResult("ocr", None, 0.0, available=False, evidence_status=EvidenceStatus.NOT_RUN)
    fields = _fields(_report(not_run))
    assert all(field.status == "unchecked" for field in fields)
    assert "OCR did not run" in fields[0].checks[0].detail


def test_retake_advice_lists_only_real_problems() -> None:
    advice = _recapture_advice({"blur": 0.0, "glare": 0.0, "low_resolution": 0.9, "screen_recapture": 1.0}, (120, 190))
    assert len(advice) == 1 and "190 x 120" in advice[0]
    assert not any("Screen capture" in line or "Photocopy" in line for line in advice)
    assert _recapture_advice({"blur": 0.95}, (500, 800))[0].startswith("The image is blurry")


def test_api_response_includes_thresholds_and_all_field_rows() -> None:
    import io
    from pathlib import Path

    from fastapi.testclient import TestClient

    from docscreen.api.main import app

    image = Path(__file__).resolve().parents[1] / "data" / "demo" / "genuine.png"
    with TestClient(app) as client:
        response = client.post(
            "/api/screen",
            files={"image": ("genuine.png", io.BytesIO(image.read_bytes()), "image/png")},
            data={"document_type": "unknown"},
        )
    assert response.status_code == 200
    body = response.json()
    assert 0 < body["thresholds"]["review"] < body["thresholds"]["reject"] <= 1
    names = [field["name"] for field in body["fields"]]
    assert "father_name" in names and "document_number" in names
    advice = body["quality"]["recapture_advice"]
    assert not any("Screen capture" in line or "Photocopy" in line for line in advice)


def test_cross_origin_calls_from_127_0_0_1_are_allowed() -> None:
    from fastapi.testclient import TestClient

    from docscreen.api.main import app

    with TestClient(app) as client:
        response = client.get("/api/demo-samples", headers={"Origin": "http://127.0.0.1:8000"})
    assert response.headers.get("access-control-allow-origin") == "http://127.0.0.1:8000"
