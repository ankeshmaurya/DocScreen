"""Tests for face-region extraction and photo replacement cues."""

from types import SimpleNamespace

import numpy as np
import pytest

from docscreen.codes.qr import QRData
from docscreen.data.attacks import generate_photo_replace
from docscreen.face import FaceModule, assess_face_consistency


class MockFaceAnalyzer:
    """Return one deterministic InsightFace-like ArcFace result."""

    def __init__(self, faces: list[object]) -> None:
        self.faces = faces

    def get(self, image: np.ndarray) -> list[object]:
        return self.faces


def _mock_face(embedding: list[float], box: tuple[int, int, int, int] = (5, 5, 45, 45)) -> object:
    return SimpleNamespace(bbox=np.asarray(box, dtype=np.float32), embedding=np.asarray(embedding))


def test_photo_replace_has_stronger_cues_than_genuine() -> None:
    image = np.full((120, 180, 3), 220, dtype=np.uint8)
    image[20:80, 110:160] = (90, 120, 150)
    replacement = np.zeros((30, 30, 3), dtype=np.uint8)
    replacement[:, :, 0] = np.tile(np.arange(30, dtype=np.uint8) * 8, (30, 1))
    replacement[:, :, 1] = 30
    replacement[:, :, 2] = 220
    forged, _ = generate_photo_replace(image, (110, 20, 50, 60), replacement)
    module = FaceModule()
    context = {"photo_box": (110, 20, 50, 60)}
    genuine = module.run(image, context)
    replaced = module.run(forged, context)
    assert genuine.available and replaced.available
    assert replaced.score > genuine.score
    assert replaced.regions[0].label == "photo"


def test_no_reference_does_not_claim_identity_similarity() -> None:
    image = np.full((80, 120, 3), 180, dtype=np.uint8)
    result = FaceModule().run(image, {"photo_box": (20, 10, 40, 50)})
    assert result.available
    assert result.details["reference_available"] is False
    assert "similarity" not in result.details


def test_legacy_similarity_contract() -> None:
    result = assess_face_consistency(0.9)
    assert result.name == "face"
    assert result.score == pytest.approx(0.1)


def test_insightface_mock_compares_aligned_embeddings() -> None:
    image = np.full((80, 120, 3), 180, dtype=np.uint8)
    analyzer = MockFaceAnalyzer([_mock_face([1.0, 0.0, 0.0])])
    selfie = np.full((40, 40, 3), 100, dtype=np.uint8)
    result = FaceModule(face_analyzer=analyzer).run(
        image,
        {"photo_box": (20, 10, 40, 50), "reference_selfie": selfie},
    )

    assert result.available
    assert result.details["similarity"] == pytest.approx(1.0)
    assert result.details["reference_available"] is True
    assert result.regions[0].label == "photo"


def test_insightface_compares_document_portrait_with_qr_portrait() -> None:
    image = np.full((80, 120, 3), 180, dtype=np.uint8)
    qr_portrait = np.full((40, 40, 3), 100, dtype=np.uint8)
    analyzer = MockFaceAnalyzer([_mock_face([1.0, 0.0, 0.0])])
    result = FaceModule(face_analyzer=analyzer).run(
        image,
        {
            "photo_box": (20, 10, 40, 50),
            "qr_data": QRData(raw="synthetic", photo=qr_portrait),
        },
    )

    assert result.available
    assert result.details["qr_similarity"] == pytest.approx(1.0)
    assert result.details["comparison_status"] == "ran"


def test_incomplete_buffalo_l_directory_is_not_loaded(tmp_path, monkeypatch) -> None:
    from docscreen.face import consistency

    model_dir = tmp_path / "buffalo_l"
    model_dir.mkdir()
    monkeypatch.setattr(
        consistency,
        "import_module",
        lambda _: pytest.fail("InsightFace must not load an incomplete local model"),
    )
    module = FaceModule(weights_path=model_dir)

    assert module._get_analyzer() is None
    assert "model files are missing" in module._load_error


@pytest.mark.parametrize(
    ("faces", "message"),
    [
        ([], "no face was found"),
        ([_mock_face([1.0, 0.0, 0.0]), _mock_face([1.0, 0.0, 0.0])], "multiple faces"),
        ([_mock_face([1.0, 0.0, 0.0], (5, 5, 15, 15))], "too small"),
    ],
)
def test_insightface_face_quality_reasons(faces: list[object], message: str) -> None:
    image = np.full((80, 120, 3), 180, dtype=np.uint8)
    result = FaceModule(face_analyzer=MockFaceAnalyzer(faces)).run(
        image, {"photo_box": (20, 10, 40, 50)}
    )

    assert result.available
    assert any(message in reason for reason in result.reasons)
