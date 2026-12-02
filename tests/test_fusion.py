"""Tests for fixed features, fusion strategies, calibration, and ablation."""

import numpy as np

from docscreen.core.schemas import DocType, ModuleResult, Verdict
from docscreen.fusion.calibration import ProbabilityCalibrator, estimate_confidence
from docscreen.fusion.features import extract_features
from docscreen.fusion.models import (
    LightGBMFusion,
    LogisticRegressionFusion,
    WeightedAverageFusion,
)
from docscreen.fusion.risk import risk_report


def _result(name: str, score: float, available: bool = True) -> ModuleResult:
    return ModuleResult(name, score, 0.9, available=available, details={"quality_result": {}})


def test_features_are_fixed_and_encode_missing_modules() -> None:
    vector = extract_features(
        [_result("quality", 0.2), _result("forensics", 0.8), _result("face", 0.0, False)],
        doc_type=DocType.PAN,
    )
    assert len(vector.values) == len(vector.names)
    assert vector.to_dict()["ocr.available"] == 0.0
    assert vector.to_dict()["doc_type.pan"] == 1.0


def test_weighted_average_handles_missing_modules() -> None:
    model = WeightedAverageFusion()
    matrix = np.array(
        [
            extract_features([_result("quality", 0.1), _result("forensics", 0.1)]).values,
            extract_features([_result("quality", 0.9), _result("forensics", 0.9)]).values,
        ]
    )
    model.fit(matrix, [0, 1])
    prediction = model.predict_proba(matrix)
    assert prediction[1] > prediction[0]


def test_logistic_and_lightgbm_strategies_handle_missing_modules() -> None:
    rows = [
        [_result("quality", 0.1), _result("ocr", 0.1, False)],
        [_result("quality", 0.9), _result("ocr", 0.9)],
        [_result("quality", 0.2), _result("ocr", 0.1, False)],
        [_result("quality", 0.8), _result("ocr", 0.8)],
    ]
    matrix = np.stack([extract_features(row).values for row in rows])
    for model in (LogisticRegressionFusion(), LightGBMFusion()):
        model.fit(matrix, [0, 1, 0, 1])
        assert model.predict_proba(matrix).shape == (4,)


def test_calibration_and_low_confidence_abstention() -> None:
    calibrator = ProbabilityCalibrator("platt").fit(
        np.array([0.05, 0.1, 0.85, 0.95]), np.array([0, 0, 1, 1])
    )
    calibrated = calibrator.predict(np.array([0.2, 0.8]))
    assert calibrated.shape == (2,)
    results = [_result("quality", 0.1), _result("forensics", 0.9, False)]
    assert 0.0 <= estimate_confidence(results, 0.9) <= 1.0
    # Only quality ran: too little evidence, so the verdict is not a forgery call.
    sparse = risk_report(results, 0.9)
    assert sparse.verdict == Verdict.INSUFFICIENT_EVIDENCE
    # Enough evidence coverage but confidence below the threshold: human review.
    covered = [_result("quality", 0.1), _result("forensics", 0.9)]
    report = risk_report(covered, 0.9, confidence_threshold=1.1)
    assert report.verdict == Verdict.SUSPICIOUS


def test_quality_failure_always_recaptures() -> None:
    quality = ModuleResult(
        "quality",
        0.0,
        0.95,
        details={"recommendation": "RECAPTURE_NEEDED"},
    )
    report = risk_report([quality, _result("forensics", 1.0)], 1.0)
    assert report.verdict == Verdict.RECAPTURE_NEEDED
