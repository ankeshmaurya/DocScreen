from pathlib import Path

import numpy as np

from scripts import verify_pretrained


def test_missing_insightface_files_are_reported_as_missing(tmp_path: Path) -> None:
    weights = tmp_path / "buffalo_l"
    weights.mkdir()

    row = verify_pretrained._run_check(
        "insightface_buffalo_l",
        [np.zeros((16, 16, 3), dtype=np.uint8)],
        {"insightface_buffalo_l": weights},
        {},
    )

    assert row["status"] == "weights missing"
    assert row["seconds_per_image"] is None
    assert "model files are missing" in row["reason"]


def test_enable_flags_only_turn_on_models_with_successful_smoke_tests(
    tmp_path: Path, monkeypatch
) -> None:
    config_path = tmp_path / "default.yaml"
    names = tuple(verify_pretrained.MODEL_FLAGS.values())
    config_path.write_text(
        "models:\n  enabled:\n"
        + "".join(f"    {name}: false\n" for name in names),
        encoding="utf-8",
    )
    monkeypatch.setattr(verify_pretrained, "CONFIG_PATH", config_path)
    rows = [
        {"model": name, "status": "ok" if name == "paddleocr" else "weights missing"}
        for name in verify_pretrained.MODEL_FLAGS
    ]

    verify_pretrained._update_enable_flags(rows)

    result = config_path.read_text(encoding="utf-8")
    assert "    paddleocr: true" in result
    assert all(f"    {name}: false" in result for name in names if name != "paddleocr")


def test_verification_report_explains_missing_weights_and_not_run_time(
    tmp_path: Path, monkeypatch
) -> None:
    output = tmp_path / "pretrained_status.md"
    monkeypatch.setattr(verify_pretrained, "OUTPUT_PATH", output)

    verify_pretrained._write_report(
        [
            {
                "model": "trufor",
                "status": "weights missing",
                "reason": "checkpoint was not found",
                "seconds_per_image": None,
                "peak_memory_mb": 12.0,
                "images_tested": 0,
            }
        ]
    )

    report = output.read_text(encoding="utf-8")
    assert "weights missing" in report
    assert "not run" in report
    assert "checkpoint was not found" in report
