"""Face extraction, identity consistency, and printed-photo tamper cues."""

from __future__ import annotations

from collections.abc import Mapping
from importlib import import_module
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from docscreen.core.base import EvidenceModule, timed
from docscreen.core.schemas import ModuleResult, Region
from docscreen.models_hub.registry import MODEL_REGISTRY

_BUFFALO_L_FILES = (
    "1k3d68.onnx",
    "2d106det.onnx",
    "det_10g.onnx",
    "genderage.onnx",
    "w600k_r50.onnx",
)


def assess_face_consistency(similarity: float | None) -> ModuleResult:
    """Convert an optional embedding similarity into legacy face evidence."""
    if similarity is None:
        return ModuleResult(
            "face",
            None,
            0.0,
            available=False,
            reasons=("face comparison was not run because no reference selfie was supplied",),
        )
    if not 0.0 <= similarity <= 1.0:
        raise ValueError("similarity must be between 0 and 1")
    risk = 1.0 - similarity
    reason = ("portrait and selfie face similarity is low",) if risk > 0.5 else ()
    return ModuleResult("face", risk, 0.9, heatmap=[[risk]], reasons=reason)


def detect_photo(
    image: np.ndarray, context: Mapping[str, Any] | None = None
) -> tuple[np.ndarray, tuple[int, int, int, int] | None, str]:
    """Detect a face with MTCNN, falling back to supplied/template photo boxes."""
    array = _rgb(image)
    context = context or {}
    for key in ("face_box", "photo_box"):
        box = _parse_box(context.get(key), array.shape[:2])
        if box is not None:
            return _crop(array, box), box, "context"
    template_box = _template_photo_box(context.get("layout_template"), array.shape[:2])
    if template_box is not None:
        return _crop(array, template_box), template_box, "layout_template"
    detector = context.get("mtcnn")
    try:
        if detector is None:
            import torch
            from facenet_pytorch import MTCNN

            detector = MTCNN(keep_all=True, device=torch.device("cpu"), post_process=False)
        boxes, probabilities = detector.detect(array)
    except (ImportError, OSError, RuntimeError, ValueError):
        boxes, probabilities = None, None
    if boxes is not None and len(boxes):
        index = int(np.argmax(probabilities)) if probabilities is not None else 0
        x1, y1, x2, y2 = boxes[index]
        box = _parse_box((x1, y1, x2 - x1, y2 - y1), array.shape[:2])
        if box is not None:
            return _crop(array, box), box, "mtcnn"
    return array, None, "unavailable"


def photo_tamper_cues(image: np.ndarray, box: tuple[int, int, int, int]) -> dict[str, float]:
    """Compare photo texture/colour and boundary continuity with its document."""
    array = _rgb(image)
    x, y, width, height = box
    photo = array[y : y + height, x : x + width]
    outside = np.concatenate(
        [
            array[max(0, y - height // 2) : y, x : x + width].reshape(-1, 3),
            array[
                y + height : min(array.shape[0], y + height + height // 2), x : x + width
            ].reshape(-1, 3),
        ]
    )
    if photo.size == 0 or outside.size == 0:
        return {"colour": 0.0, "sharpness": 0.0, "noise": 0.0, "halo": 0.0}
    colour = float(np.clip(np.linalg.norm(photo.mean((0, 1)) - outside.mean(0)) / 255.0, 0, 1))
    photo_gray = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)
    outside_gray = cv2.cvtColor(outside.reshape(-1, width, 3), cv2.COLOR_RGB2GRAY)
    sharpness = float(
        np.clip(
            abs(
                cv2.Laplacian(photo_gray, cv2.CV_32F).var()
                - cv2.Laplacian(outside_gray, cv2.CV_32F).var()
            )
            / 500.0,
            0,
            1,
        )
    )
    photo_noise = float(np.std(photo_gray - cv2.GaussianBlur(photo_gray, (0, 0), 1.2)))
    outside_noise = float(np.std(outside_gray - cv2.GaussianBlur(outside_gray, (0, 0), 1.2)))
    noise = float(np.clip(abs(photo_noise - outside_noise) / 30.0, 0, 1))
    edges = cv2.Canny(cv2.cvtColor(array, cv2.COLOR_RGB2GRAY), 60, 160)
    ring = np.zeros(edges.shape, dtype=np.uint8)
    ring[
        max(0, y - 2) : min(edges.shape[0], y + height + 2),
        max(0, x - 2) : min(edges.shape[1], x + width + 2),
    ] = 1
    ring[y : y + height, x : x + width] = 0
    halo = float(np.clip(edges[ring.astype(bool)].mean() / 255.0, 0, 1))
    return {"colour": colour, "sharpness": sharpness, "noise": noise, "halo": halo}


class FaceModule(EvidenceModule):
    """Run buffalo_l face consistency and preserve photo-tamper evidence."""

    name = "face"

    def __init__(
        self,
        *,
        face_analyzer: Any | None = None,
        weights_path: str | Path | None = None,
        min_face_size: int = 32,
        det_size: tuple[int, int] = (640, 640),
        mtcnn: Any | None = None,
        resnet: Any | None = None,
        use_pretrained: bool = True,
    ) -> None:
        del mtcnn, resnet
        self._face_analyzer = face_analyzer
        self._weights_path = Path(
            weights_path or MODEL_REGISTRY["insightface_buffalo_l"].path
        )
        self._min_face_size = min_face_size
        self._det_size = det_size
        self._use_pretrained = use_pretrained
        self._load_error: str | None = None

    @timed
    def run(self, image: np.ndarray, context: Mapping[str, Any]) -> ModuleResult:
        """Return identity similarity and photo-tamper evidence."""
        array = _rgb(image)
        box = _context_photo_box(context, array.shape[:2])
        source = "context" if box is not None else "insightface"
        analyzer = self._get_analyzer()
        photo = _crop(array, box) if box is not None else array
        photo_faces, photo_error = _detect_faces(analyzer, photo, self._min_face_size)
        if analyzer is None and self._load_error is not None:
            photo_error = self._load_error
        if box is None and photo_faces and photo_error is None:
            box = _face_box(photo_faces[0], array.shape[:2])
            photo = _crop(array, box)
        if box is None:
            return ModuleResult(
                self.name,
                None,
                0.0,
                available=False,
                reasons=[photo_error or "document photo region could not be detected"],
                details={
                    "detection_source": source,
                    "comparison_status": (
                        "not_run"
                        if context.get("reference_selfie") is not None
                        or getattr(context.get("qr_data"), "photo", None) is not None
                        else "not_applicable"
                    ),
                },
            )
        cues = photo_tamper_cues(image, box)
        cue_score, reasons = _cue_evidence(cues)
        reasons.extend([photo_error] if photo_error else [])
        photo_embedding = _face_embedding(photo_faces[0]) if photo_faces else None
        selfie_embedding, selfie_error = _reference_embedding(
            context, analyzer, self._min_face_size
        )
        qr_embedding, qr_error = _qr_portrait_embedding(
            context, analyzer, self._min_face_size
        )
        if selfie_error:
            reasons.append(selfie_error)
        if qr_error:
            reasons.append(qr_error)
        selfie_similarity = (
            _cosine(photo_embedding, selfie_embedding)
            if photo_embedding is not None and selfie_embedding is not None
            else None
        )
        qr_similarity = (
            _cosine(photo_embedding, qr_embedding)
            if photo_embedding is not None and qr_embedding is not None
            else None
        )
        similarity = selfie_similarity if selfie_similarity is not None else qr_similarity
        score = cue_score
        confidence = 0.5
        details: dict[str, Any] = {
            "detection_source": source,
            "photo_box": box,
            "photo_cues": cues,
            "reference_available": selfie_embedding is not None or qr_embedding is not None,
            "comparison_status": (
                "ran"
                if similarity is not None
                else (
                    "not_run"
                    if context.get("reference_selfie") is not None
                    or getattr(context.get("qr_data"), "photo", None) is not None
                    else "not_applicable"
                )
            ),
            "face_count": len(photo_faces),
            "weights_path": str(self._weights_path),
        }
        if similarity is not None:
            score = float(np.clip(0.55 * (1.0 - similarity) + 0.45 * cue_score, 0, 1))
            confidence = 0.9
            details["similarity"] = similarity
            if similarity < 0.55:
                reference_name = (
                    "reference selfie"
                    if selfie_similarity is not None
                    else "QR portrait"
                )
                reasons.append(
                    f"document portrait and {reference_name} cosine similarity is low"
                )
        if selfie_similarity is not None:
            details["selfie_similarity"] = selfie_similarity
        if qr_similarity is not None:
            details["qr_similarity"] = qr_similarity
        if similarity is None and photo_error is None and (
            context.get("reference_selfie") is not None
            or getattr(context.get("qr_data"), "photo", None) is not None
        ):
            reasons.append("face comparison was unavailable")
        region = Region(float(box[0]), float(box[1]), float(box[2]), float(box[3]), score, "photo")
        return ModuleResult(
            self.name,
            score,
            confidence,
            reasons=reasons,
            regions=[region],
            heatmap=_photo_heatmap(image.shape[:2], box, score),
            details=details,
        )

    def _get_analyzer(self) -> Any | None:
        """Load buffalo_l once, returning None when optional weights are unavailable."""
        if self._face_analyzer is not None or self._load_error is not None:
            return self._face_analyzer
        if not self._use_pretrained:
            self._load_error = "InsightFace buffalo_l is disabled in configs/default.yaml"
            return None
        if not self._weights_path.is_dir():
            self._load_error = f"InsightFace buffalo_l weights are missing at {self._weights_path}"
            return None
        missing = [
            name for name in _BUFFALO_L_FILES if not (self._weights_path / name).is_file()
        ]
        if missing:
            self._load_error = (
                f"InsightFace buffalo_l model files are missing at "
                f"{self._weights_path}: {', '.join(missing)}"
            )
            return None
        try:
            face_module = import_module("insightface.app")
            self._face_analyzer = face_module.FaceAnalysis(
                name="buffalo_l",
                root=str(self._weights_path.parent.parent),
                providers=["CPUExecutionProvider"],
            )
            self._face_analyzer.prepare(ctx_id=-1, det_size=self._det_size)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            self._load_error = f"InsightFace buffalo_l is unavailable: {error}"
        return self._face_analyzer


def _cosine(first: np.ndarray, second: np.ndarray) -> float:
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator == 0:
        return 0.0
    return float(np.clip((np.dot(first, second) / denominator + 1.0) / 2.0, 0, 1))


def _context_photo_box(
    context: Mapping[str, Any], shape: tuple[int, int]
) -> tuple[int, int, int, int] | None:
    """Resolve a supplied document-photo box before invoking face detection."""
    for key in ("face_box", "photo_box"):
        box = _parse_box(context.get(key), shape)
        if box is not None:
            return box
    return _template_photo_box(context.get("layout_template"), shape)


def _detect_faces(
    analyzer: Any | None, image: np.ndarray, min_face_size: int
) -> tuple[list[Any], str | None]:
    """Detect exactly one sufficiently large face in an RGB image."""
    if analyzer is None:
        return [], "InsightFace buffalo_l face detector is unavailable"
    try:
        faces = list(analyzer.get(cv2.cvtColor(_rgb(image), cv2.COLOR_RGB2BGR)))
    except (OSError, RuntimeError, ValueError) as error:
        return [], f"InsightFace face detection failed: {error}"
    if not faces:
        return [], "no face was found in the document photo"
    if len(faces) > 1:
        return [], "multiple faces were found in the document photo"
    face = faces[0]
    bbox = np.asarray(getattr(face, "bbox", ()), dtype=np.float32).reshape(-1)
    if bbox.size != 4 or min(bbox[2] - bbox[0], bbox[3] - bbox[1]) < min_face_size:
        return [], "the detected face is too small for reliable recognition"
    return [face], None


def _face_box(face: Any, shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """Convert an InsightFace bounding box into a clipped image-space box."""
    bbox = np.asarray(getattr(face, "bbox", ()), dtype=np.float32).reshape(-1)
    if bbox.size != 4:
        return None
    return _parse_box(
        (bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1]),
        shape,
    )


def _face_embedding(face: Any) -> np.ndarray | None:
    """Read the ArcFace embedding emitted by an InsightFace face object."""
    value = getattr(face, "normed_embedding", None)
    if value is None:
        value = getattr(face, "embedding", None)
    if value is None:
        return None
    return np.asarray(value, dtype=np.float32).reshape(-1)


def _reference_embedding(
    context: Mapping[str, Any], analyzer: Any | None, min_face_size: int
) -> tuple[np.ndarray | None, str | None]:
    """Detect and embed one face in the optional reference selfie."""
    direct = context.get("reference_embedding")
    if direct is not None:
        return np.asarray(direct, dtype=np.float32).reshape(-1), None
    reference = context.get("reference_selfie")
    if reference is None:
        return None, None
    if isinstance(reference, (str, Path)):
        reference = cv2.imread(str(reference), cv2.IMREAD_COLOR)
        if reference is None:
            return None, "reference selfie could not be loaded"
        reference = cv2.cvtColor(reference, cv2.COLOR_BGR2RGB)
    faces, error = _detect_faces(analyzer, np.asarray(reference), min_face_size)
    if error:
        return None, error.replace("document photo", "reference selfie")
    embedding = _face_embedding(faces[0])
    return embedding, None if embedding is not None else "reference face embedding was unavailable"


def _qr_portrait_embedding(
    context: Mapping[str, Any], analyzer: Any | None, min_face_size: int
) -> tuple[np.ndarray | None, str | None]:
    qr_data = context.get("qr_data")
    portrait = getattr(qr_data, "photo", None)
    if portrait is None:
        return None, None
    image = np.asarray(portrait)
    if image.ndim == 3 and image.shape[2] >= 3:
        image = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2RGB)
    faces, error = _detect_faces(analyzer, image, min_face_size)
    if error:
        return None, error.replace("document photo", "QR portrait")
    embedding = _face_embedding(faces[0])
    return embedding, None if embedding is not None else "QR portrait embedding was unavailable"


def _cue_evidence(cues: Mapping[str, float]) -> tuple[float, list[str]]:
    """Score and explain preserved photo-level tamper cues."""
    score = float(
        np.clip(
            0.35 * cues["colour"]
            + 0.25 * cues["sharpness"]
            + 0.2 * cues["noise"]
            + 0.2 * cues["halo"],
            0,
            1,
        )
    )
    reasons = []
    if cues["colour"] > 0.35:
        reasons.append("photo colour statistics differ from the surrounding document")
    if cues["sharpness"] > 0.35:
        reasons.append("photo sharpness differs from the surrounding document")
    if cues["noise"] > 0.35:
        reasons.append("photo noise statistics differ from the surrounding document")
    if cues["halo"] > 0.45:
        reasons.append("an edge discontinuity or halo is visible around the photo")
    return score, reasons


def _template_photo_box(template: Any, shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
    if not isinstance(template, Mapping):
        return None
    elements = template.get("elements", template)
    photo = elements.get("photo", {}) if isinstance(elements, Mapping) else {}
    value = photo.get("box") if isinstance(photo, Mapping) else photo
    return _parse_box(value, shape, normalized=True)


def _parse_box(
    value: Any, shape: tuple[int, int], normalized: bool = False
) -> tuple[int, int, int, int] | None:
    if isinstance(value, Mapping):
        value = [value.get(key) for key in ("x", "y", "w", "h")]
    if value is None or len(value) != 4:
        return None
    try:
        numbers = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    if normalized or max(numbers) <= 1:
        numbers = [
            numbers[0] * shape[1],
            numbers[1] * shape[0],
            numbers[2] * shape[1],
            numbers[3] * shape[0],
        ]
    x, y, width, height = (int(round(item)) for item in numbers)
    x, y = max(0, x), max(0, y)
    width = min(width, shape[1] - x)
    height = min(height, shape[0] - y)
    return (x, y, width, height) if width > 0 and height > 0 else None


def _crop(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, width, height = box
    return image[y : y + height, x : x + width]


def _photo_heatmap(
    shape: tuple[int, ...], box: tuple[int, int, int, int], score: float
) -> np.ndarray:
    result = np.zeros(shape[:2], dtype=np.float32)
    x, y, width, height = box
    result[y : y + height, x : x + width] = score
    return result


def _rgb(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError("image must have shape (height, width, 3)")
    return np.clip(array[:, :, :3], 0, 255).astype(np.uint8)
