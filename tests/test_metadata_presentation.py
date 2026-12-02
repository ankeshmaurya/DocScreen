"""Tests for metadata and presentation evidence."""

from pathlib import Path

import numpy as np
from PIL import Image, PngImagePlugin

from docscreen.data.degrade import photocopy, screen_capture
from docscreen.metadata import inspect_metadata, read_metadata
from docscreen.presentation import (
    PresentationModule,
    assess_presentation_attack,
    presentation_features,
)


def test_metadata_editor_and_missing_metadata_are_low_confidence(tmp_path: Path) -> None:
    image_path = tmp_path / "edited.png"
    info = PngImagePlugin.PngInfo()
    info.add_text("Software", "Adobe Photoshop")
    Image.fromarray(np.full((20, 20, 3), 120, dtype=np.uint8)).save(image_path, pnginfo=info)
    result = inspect_metadata(image_path)
    assert result.score >= 0.6
    assert result.confidence < 0.6
    assert any("editing software" in reason for reason in result.reasons)

    missing = inspect_metadata({})
    # Absent metadata is missing evidence, never a risk score.
    assert missing.score is None
    assert missing.confidence == 0.0
    assert not missing.available


def test_metadata_reads_file_properties(tmp_path: Path) -> None:
    path = tmp_path / "photo.png"
    Image.fromarray(np.zeros((10, 10, 3), dtype=np.uint8)).save(path)
    values = read_metadata(path)
    assert values["format"] == "PNG"
    assert "file_size" in values


def test_presentation_simulators_produce_features() -> None:
    genuine = np.full((96, 128, 3), 150, dtype=np.uint8)
    screen = screen_capture(genuine, 1.0)
    printed = photocopy(genuine, 0.8)
    screen_features = presentation_features(screen)
    printed_features = presentation_features(printed)
    assert set(screen_features) == {"moire", "glare", "bezel", "gamut", "print"}
    assert all(0.0 <= value <= 1.0 for value in screen_features.values())
    assert all(0.0 <= value <= 1.0 for value in printed_features.values())


def test_presentation_module_flags_explicit_and_image_cues() -> None:
    image = np.full((96, 128, 3), 150, dtype=np.uint8)
    result = PresentationModule().run(image, {"screen_capture": True})
    assert result.available
    assert result.score > 0.5
    assert any("screen presentation" in reason for reason in result.reasons)
    legacy = assess_presentation_attack(printed_document=True)
    assert legacy.score > 0
