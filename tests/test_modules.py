"""Smoke tests ensuring every pipeline package is importable."""

import importlib

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "preprocessing",
        "data",
        "quality",
        "ocr",
        "forensics",
        "layout",
        "codes",
        "face",
        "metadata",
        "presentation",
        "fusion",
        "explain",
        "baselines",
        "experiments",
        "api",
        "app",
    ],
)
def test_pipeline_module_imports(module: str) -> None:
    if module in {"baselines", "experiments"}:
        pytest.importorskip("torch")
    assert importlib.import_module(f"docscreen.{module}")
