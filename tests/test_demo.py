"""Regression tests for the visible CPU-only demo."""

from pathlib import Path

from docscreen.demo import run_demo_pipeline
from docscreen.preprocessing import load_image
from scripts.make_demo_samples import create_samples


def test_pipeline_runs_on_every_demo_image(tmp_path: Path) -> None:
    demo = create_samples(tmp_path)
    images = [path for path in demo.glob("*.png") if not path.stem.endswith("_mask")]
    assert len(images) == 10
    for path in images:
        report, _, _, _ = run_demo_pipeline(load_image(path))
        assert report.verdict.value
        assert 0.0 <= report.risk_score <= 1.0


def test_blurry_genuine_requires_recapture(tmp_path: Path) -> None:
    demo = create_samples(tmp_path)
    report, _, _, _ = run_demo_pipeline(load_image(demo / "blurry_genuine.png"))
    assert report.verdict.value == "RECAPTURE_NEEDED"


def test_splice_is_riskier_than_genuine(tmp_path: Path) -> None:
    # Splice is the attack the detector separates most reliably (see results/patch_forensics).
    demo = create_samples(tmp_path)
    genuine, _, _, _ = run_demo_pipeline(load_image(demo / "genuine.png"))
    spliced, _, _, _ = run_demo_pipeline(load_image(demo / "splice.png"))
    assert spliced.risk_score > genuine.risk_score
