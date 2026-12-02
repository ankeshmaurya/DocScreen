"""Swappable OCR engine interfaces and OCR backend implementations."""

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OCRDetection:
    """One OCR text detection."""

    text: str
    confidence: float
    box: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class OCRResult:
    """OCR output normalized across engines."""

    text: str
    confidence: float
    detections: tuple[OCRDetection, ...]


class OCREngine(Protocol):
    """Interface implemented by OCR backends."""

    def read(self, image: np.ndarray) -> OCRResult:
        """Extract text and geometry from an image."""


def _resize_image(image: np.ndarray, max_image_side: int) -> tuple[np.ndarray, float, float]:
    """Resize an image for inference and return x/y scales to restore geometry."""
    if max_image_side <= 0:
        raise ValueError("max_image_side must be positive")
    height, width = image.shape[:2]
    largest_side = max(height, width)
    if largest_side <= max_image_side:
        return image, 1.0, 1.0
    scale = max_image_side / largest_side
    resized = np.asarray(cv2.resize(image, (round(width * scale), round(height * scale))))
    return resized, width / resized.shape[1], height / resized.shape[0]


@lru_cache(maxsize=4)
def _reader(languages: tuple[str, ...], gpu: bool, download_enabled: bool) -> object:
    try:
        import easyocr
    except ImportError as error:
        raise RuntimeError("EasyOCR is unavailable; install the ml extra") from error
    return easyocr.Reader(list(languages), gpu=gpu, download_enabled=download_enabled)


class EasyOCREngine:
    """EasyOCR adapter with cached model readers."""

    def __init__(
        self,
        languages: tuple[str, ...] = ("en",),
        gpu: bool = False,
        max_image_side: int = 1600,
        download_enabled: bool = True,
    ) -> None:
        self.languages = languages
        self.gpu = gpu
        self.max_image_side = max_image_side
        self.download_enabled = download_enabled

    def read(self, image: np.ndarray) -> OCRResult:
        """Run EasyOCR and normalize its output."""
        reader = _reader(self.languages, self.gpu, self.download_enabled)
        working, scale_x, scale_y = _resize_image(image, self.max_image_side)
        detections = tuple(
            OCRDetection(
                str(text),
                float(confidence),
                tuple((float(point[0]) * scale_x, float(point[1]) * scale_y) for point in box),
            )
            for box, text, confidence in reader.readtext(working)
        )
        confidence = float(np.mean([item.confidence for item in detections])) if detections else 0.0
        return OCRResult(" ".join(item.text for item in detections), confidence, detections)


@lru_cache(maxsize=4)
def _paddle_reader(
    language: str,
    model_name: str,
    device: str,
    use_doc_orientation_classify: bool,
    use_doc_unwarping: bool,
    use_textline_orientation: bool,
    detection_model_dir: str | None,
    recognition_model_dir: str | None,
) -> object:
    """Create a cached PaddleOCR 3.x pipeline."""
    try:
        paddleocr = import_module("paddleocr")
    except ImportError as error:
        raise RuntimeError("PaddleOCR is unavailable; install the ml extra") from error
    model_paths = {}
    if detection_model_dir is not None:
        model_paths["text_detection_model_dir"] = detection_model_dir
    if recognition_model_dir is not None:
        model_paths["text_recognition_model_dir"] = recognition_model_dir
    return paddleocr.PaddleOCR(
        lang=language,
        ocr_version=model_name,
        device=device,
        use_doc_orientation_classify=use_doc_orientation_classify,
        use_doc_unwarping=use_doc_unwarping,
        use_textline_orientation=use_textline_orientation,
        **model_paths,
    )


def _validate_local_paddle_model(path: str | Path) -> None:
    """Reject incomplete local model directories before PaddleOCR can fetch weights."""
    directory = Path(path)
    if not directory.is_dir():
        raise FileNotFoundError(f"local PaddleOCR model directory is missing: {directory}")
    required = ("inference.yml", "inference.pdmodel", "inference.pdiparams")
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"local PaddleOCR model directory is incomplete: {directory}; missing "
            f"{', '.join(missing)}"
        )


def _as_mapping(value: object) -> Mapping[str, Any]:
    """Extract a mapping from a PaddleOCR result object."""
    payload = getattr(value, "json", None)
    if callable(payload):
        payload = payload()
    if isinstance(payload, str):
        payload = json.loads(payload)
    if isinstance(payload, Mapping):
        nested = payload.get("res")
        return nested if isinstance(nested, Mapping) else payload
    if isinstance(value, Mapping):
        nested = value.get("res")
        return nested if isinstance(nested, Mapping) else value
    return {}


def _paddle_detections(result: object, scale_x: float, scale_y: float) -> tuple[OCRDetection, ...]:
    """Normalize one PaddleOCR 3.x result into the project detection format."""
    data = _as_mapping(result)
    texts = data.get("rec_texts", ())
    scores = data.get("rec_scores", ())
    boxes = data.get("rec_polys", data.get("dt_polys", data.get("rec_boxes", ())))
    detections = []
    for box, text, score in zip(boxes, texts, scores, strict=False):
        points = np.asarray(box).reshape(-1, 2)
        detections.append(
            OCRDetection(
                str(text),
                float(score),
                tuple((float(point[0]) * scale_x, float(point[1]) * scale_y) for point in points),
            )
        )
    return tuple(detections)


class PaddleOCREngine:
    """PaddleOCR 3.x mobile-tier adapter with an EasyOCR fallback."""

    def __init__(
        self,
        languages: tuple[str, ...] = ("en",),
        max_image_side: int = 1600,
        model_name: str = "PP-OCRv5",
        device: str = "cpu",
        use_doc_orientation_classify: bool = False,
        use_doc_unwarping: bool = False,
        use_textline_orientation: bool = False,
        detection_model_dir: str | None = None,
        recognition_model_dir: str | None = None,
        fallback_to_easyocr: bool = True,
    ) -> None:
        self.languages = languages
        self.max_image_side = max_image_side
        self.model_name = model_name
        self.device = device
        try:
            for model_dir in (detection_model_dir, recognition_model_dir):
                if model_dir is not None:
                    _validate_local_paddle_model(model_dir)
            self._reader = _paddle_reader(
                languages[0],
                model_name,
                device,
                use_doc_orientation_classify,
                use_doc_unwarping,
                use_textline_orientation,
                detection_model_dir,
                recognition_model_dir,
            )
            self._fallback: EasyOCREngine | None = None
            self._load_error: Exception | None = None
        except (ImportError, RuntimeError, OSError) as error:
            if not fallback_to_easyocr:
                self._reader = None
                self._fallback = None
                self._load_error = error
                return
            logger.warning("PaddleOCR unavailable; falling back to EasyOCR: %s", error)
            self._reader = None
            self._fallback = EasyOCREngine(languages, max_image_side=max_image_side)
            self._load_error = None

    def read(self, image: np.ndarray) -> OCRResult:
        """Run PaddleOCR and normalize its output, or use EasyOCR when unavailable."""
        if self._load_error is not None:
            raise RuntimeError(
                f"PaddleOCR failed to load: {self._load_error}"
            ) from self._load_error
        if self._fallback is not None:
            return self._fallback.read(image)
        working, scale_x, scale_y = _resize_image(image, self.max_image_side)
        if self._reader is None:
            raise RuntimeError("PaddleOCR reader is not initialized")
        results = self._reader.predict(working)
        detections = tuple(
            detection
            for result in results
            for detection in _paddle_detections(result, scale_x, scale_y)
        )
        confidence = float(np.mean([item.confidence for item in detections])) if detections else 0.0
        return OCRResult(" ".join(item.text for item in detections), confidence, detections)


def create_ocr_engine(config: Mapping[str, Any] | object | None = None) -> OCREngine:
    """Build the configured OCR engine, defaulting to EasyOCR."""
    section: Mapping[str, Any] = {}
    if isinstance(config, Mapping):
        candidate = config.get("ocr", config)
        section = candidate if isinstance(candidate, Mapping) else {}
    elif config is not None:
        candidate = getattr(config, "ocr", {})
        section = candidate if isinstance(candidate, Mapping) else {}
    models: Mapping[str, Any] = {}
    if isinstance(config, Mapping):
        candidate = config.get("models", {})
        models = candidate if isinstance(candidate, Mapping) else {}
    elif config is not None:
        candidate = getattr(config, "models", {})
        models = candidate if isinstance(candidate, Mapping) else {}
    configured_languages = section.get("languages", ("en",))
    if isinstance(configured_languages, str):
        languages = (configured_languages,)
    else:
        languages = tuple(str(language) for language in configured_languages)
    max_image_side = int(section.get("max_image_side", 1600))
    enabled = models.get("enabled", {})
    enabled = enabled if isinstance(enabled, Mapping) else {}
    if bool(enabled.get("paddleocr", False)):
        weights = models.get("weights", {})
        weights = weights if isinstance(weights, Mapping) else {}
        detection_model_dir = weights.get("paddleocr_detection")
        recognition_model_dir = weights.get("paddleocr_recognition")
        if not detection_model_dir or not recognition_model_dir:
            raise ValueError(
                "PaddleOCR is enabled but local detection and recognition model "
                "directories are not configured"
            )
        return PaddleOCREngine(
            languages=languages,
            max_image_side=max_image_side,
            model_name=str(section.get("model", "PP-OCRv5")),
            device=str(section.get("device", "cpu")),
            use_doc_orientation_classify=bool(
                section.get("use_doc_orientation_classify", False)
            ),
            use_doc_unwarping=bool(section.get("use_doc_unwarping", False)),
            use_textline_orientation=bool(section.get("use_textline_orientation", False)),
            detection_model_dir=str(detection_model_dir),
            recognition_model_dir=str(recognition_model_dir),
            fallback_to_easyocr=False,
        )
    engine = str(section.get("engine", "easyocr")).lower()
    if engine == "easyocr":
        return EasyOCREngine(
            languages,
            gpu=bool(section.get("gpu", False)),
            max_image_side=max_image_side,
        )
    if engine == "paddleocr":
        weights = models.get("weights", {})
        weights = weights if isinstance(weights, Mapping) else {}
        detection_model_dir = weights.get("paddleocr_detection")
        recognition_model_dir = weights.get("paddleocr_recognition")
        if not detection_model_dir or not recognition_model_dir:
            raise ValueError(
                "PaddleOCR requires configured local detection and recognition model "
                "directories; automatic downloads are disabled"
            )
        return PaddleOCREngine(
            languages=languages,
            max_image_side=max_image_side,
            model_name=str(section.get("model", "PP-OCRv5")),
            device=str(section.get("device", "cpu")),
            use_doc_orientation_classify=bool(section.get("use_doc_orientation_classify", False)),
            use_doc_unwarping=bool(section.get("use_doc_unwarping", False)),
            use_textline_orientation=bool(section.get("use_textline_orientation", False)),
            detection_model_dir=str(detection_model_dir),
            recognition_model_dir=str(recognition_model_dir),
            fallback_to_easyocr=False,
        )
    raise ValueError("OCR engine must be one of: paddleocr, easyocr")


class StaticOCREngine:
    """Small deterministic engine useful for tests and rules-only inference."""

    def __init__(self, result: OCRResult) -> None:
        self.result = result

    def read(self, image: np.ndarray) -> OCRResult:
        """Return the configured OCR result."""
        return self.result
