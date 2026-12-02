"""End-to-end deterministic MVP screening pipeline."""

import json
import os
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np

from docscreen.codes import CodesModule
from docscreen.codes.qr import decode_qr
from docscreen.core.base import EvidenceModule, safe_run
from docscreen.core.config import load_config
from docscreen.core.pipeline import fuse_results
from docscreen.core.schemas import (
    DocType,
    EvidenceStatus,
    ModuleResult,
    ScreeningResult,
)
from docscreen.face.consistency import FaceModule
from docscreen.forensics.ngiml_module import NGIMLModule
from docscreen.forensics.patch_model import PatchForensicsModule
from docscreen.forensics.trufor_module import TruForModule
from docscreen.layout import LayoutModule
from docscreen.layout.ppdoclayout_module import PPDocLayoutModule
from docscreen.metadata import inspect_metadata
from docscreen.ocr.engine import OCREngine, OCRResult
from docscreen.ocr.module import OCRModule
from docscreen.ocr.validation import validate_text
from docscreen.presentation import assess_presentation_attack
from docscreen.quality import assess_quality

_MODULE_NAMES = (
    "quality",
    "ocr",
    "forensics",
    "layout",
    "codes",
    "face",
    "metadata",
    "presentation",
)
_PRETRAINED_INSTANCES: dict[tuple[str, str, str], object] = {}


_FORENSICS = PatchForensicsModule()
_CALIBRATION_FILE = Path(__file__).resolve().parents[2] / "configs" / "fusion_calibration.json"


def calibrated_thresholds() -> dict[str, float]:
    """Verdict thresholds chosen on validation documents, if a calibration file exists."""
    try:
        data = json.loads(_CALIBRATION_FILE.read_text(encoding="utf-8"))
        return {"review_risk": float(data["review_risk"]), "reject_risk": float(data["reject_risk"])}
    except (OSError, KeyError, ValueError):
        return {}
_TEMPLATE_DIR = Path(__file__).resolve().parents[2] / "configs" / "layout_templates"
_ROOT = Path(__file__).resolve().parents[2]


def _configured_path(value: object, default: str) -> Path:
    path = Path(str(value or default))
    return path if path.is_absolute() else _ROOT / path


def _pretrained_module(
    name: str, config: Mapping[str, object]
) -> EvidenceModule:
    """Return one cached optional module configured with local weights only."""
    models = config.get("models", {})
    models = models if isinstance(models, Mapping) else {}
    weights = models.get("weights", {})
    weights = weights if isinstance(weights, Mapping) else {}
    if name == "trufor":
        weights_path = _configured_path(
            weights.get("trufor"), "weights/trufor/trufor.pth"
        )
        repository = models.get("trufor_repo") or os.environ.get("TRUFOR_REPO")
        key = (name, str(weights_path), str(repository or ""))
        if key not in _PRETRAINED_INSTANCES:
            _PRETRAINED_INSTANCES[key] = TruForModule(
                weights_path, repo_path=repository, device="cpu"
            )
    elif name == "ngiml":
        weights_path = _configured_path(
            weights.get("ngiml"), "weights/ngiml/CASIA2-EffNet-42.pt"
        )
        model_options = models.get("ngiml", {})
        model_options = model_options if isinstance(model_options, Mapping) else {}
        repository = model_options.get("inference_repo") or os.environ.get("NGIML_REPO")
        key = (name, str(weights_path), str(repository or ""))
        if key not in _PRETRAINED_INSTANCES:
            _PRETRAINED_INSTANCES[key] = NGIMLModule(
                weights_path, repo_path=repository, device="cpu"
            )
    elif name == "ppdoclayout":
        weights_path = _configured_path(
            weights.get("pp_doclayoutv3"), "weights/pp_doclayoutv3/model.pdmodel"
        )
        key = (name, str(weights_path), str(_TEMPLATE_DIR))
        if key not in _PRETRAINED_INSTANCES:
            _PRETRAINED_INSTANCES[key] = PPDocLayoutModule(
                _TEMPLATE_DIR, weights_path=weights_path
            )
    else:
        raise ValueError(f"unknown pretrained module: {name}")
    return _PRETRAINED_INSTANCES[key]


def _layout_result(
    image: np.ndarray, context: Mapping[str, object], detected_type: str | None
) -> ModuleResult:
    """Template-based layout check; reports not_run instead of scoring a guess."""
    if not (_TEMPLATE_DIR.is_dir() and any(_TEMPLATE_DIR.glob("*.json"))):
        return _not_run("layout", "No layout templates are installed")
    if context.get("ocr_result") is None:
        return _not_run("layout", "Layout check needs OCR text positions, and OCR did not run")
    doc_type = str(context.get("document_type") or "unknown")
    if doc_type in {"unknown", "other"} and detected_type:
        doc_type = detected_type
    module = LayoutModule(_TEMPLATE_DIR)
    if doc_type not in module.templates:
        return _not_run("layout", f"No layout template for document type '{doc_type}'")
    return safe_run(module, image, {**context, "document_type": doc_type})


def _not_run(name: str, reason: str) -> ModuleResult:
    return ModuleResult(
        name,
        None,
        0.0,
        available=False,
        reasons=[reason],
        evidence_status=EvidenceStatus.NOT_RUN,
    )


def screen_document(
    image: np.ndarray,
    *,
    text: str | None = None,
    document_type: str = "unknown",
    metadata: Mapping[str, object] | None = None,
    code_present: bool = False,
    code_valid: bool | None = None,
    face_similarity: float | None = None,
    screen_capture: bool = False,
    printed_document: bool = False,
    ocr_engine: OCREngine | None = None,
    enabled_modules: set[str] | None = None,
    reference_selfie: np.ndarray | None = None,
    progress_callback: Callable[[str, str], None] | None = None,
    quality_image: np.ndarray | None = None,
) -> ScreeningResult:
    """Run available evidence modules and fuse only evidence that was obtained."""
    config = load_config()
    enabled_models = config.models.get("enabled", {})
    enabled_models = enabled_models if isinstance(enabled_models, Mapping) else {}
    selected = (
        set(_MODULE_NAMES)
        | {
            name
            for name, flag in (
                ("trufor", "trufor"),
                ("ngiml", "ngiml"),
                ("face", "insightface_buffalo_l"),
                ("ppdoclayout", "pp_doclayoutv3"),
            )
            if bool(enabled_models.get(flag, False))
        }
        if enabled_modules is None
        else enabled_modules
    )
    if progress_callback is not None:
        progress_callback("preprocessing", "completed")

    ocr_result: OCRResult | None = None

    def run_ocr() -> ModuleResult:
        nonlocal ocr_result
        if "ocr" not in selected:
            return _not_run("ocr", "OCR validation was not selected")
        if ocr_engine is not None:
            module = OCRModule(ocr_engine)
            result = safe_run(module, image, {"document_type": document_type})
            ocr_result = module.last_result
            return result
        if text is not None:
            return validate_text(text, document_type)
        return _not_run("ocr", "OCR was not run; no OCR engine or text was supplied")

    ocr_output = _run_stage(progress_callback, "ocr", run_ocr)
    ocr_details = ocr_output.details
    context: dict[str, object] = {
        "document_type": document_type,
        "ocr_result": ocr_result,
        "ocr_fields": ocr_details.get("fields"),
        "reference_selfie": reference_selfie,
        "qr_data": decode_qr(image),
        "screen_capture": screen_capture,
        "printed_document": printed_document,
        "code_present": code_present,
        "code_valid": code_valid,
    }

    def execute(name: str, operation: Callable[[], ModuleResult]) -> ModuleResult:
        if name not in selected:
            return _not_run(name, f"{name} module was not selected")
        return _run_stage(progress_callback, name, operation)

    results = [
        execute(
            "quality",
            lambda: assess_quality(quality_image if quality_image is not None else image),
        ),
        ocr_output,
        execute("forensics", lambda: safe_run(_FORENSICS, image, context)),
        execute(
            "layout",
            lambda: _layout_result(image, context, ocr_details.get("document_type")),
        ),
        execute("codes", lambda: CodesModule().run(image, context)),
        execute(
            "face",
            lambda: FaceModule(
                weights_path=_configured_path(
                    config.models.get("weights", {}).get("insightface_buffalo_l")
                    if isinstance(config.models.get("weights", {}), Mapping)
                    else None,
                    "weights/insightface/models/buffalo_l",
                ),
                min_face_size=int(config.face.get("min_face_size", 32)),
                det_size=tuple(config.face.get("detection_size", (640, 640))),
                use_pretrained=bool(enabled_models.get("insightface_buffalo_l", False)),
            ).run(image, context),
        ),
        execute(
            "metadata",
            lambda: inspect_metadata(metadata if metadata is not None else {}),
        )
        if metadata is not None
        else _not_run("metadata", "metadata was not provided"),
        execute(
            "presentation",
            lambda: assess_presentation_attack(
                image=image,
                screen_capture=screen_capture,
                printed_document=printed_document,
            ),
        )
        if (screen_capture or printed_document)
        else _not_run(
            "presentation",
            "Presentation-attack detection is experimental and uncalibrated; "
            "it runs only when a screen or print capture is flagged",
        ),
    ]
    for module_name, flag in (
        ("trufor", "trufor"),
        ("ngiml", "ngiml"),
        ("ppdoclayout", "pp_doclayoutv3"),
    ):
        if module_name not in selected:
            results.append(_not_run(module_name, f"{module_name} module was not selected"))
        elif not bool(enabled_models.get(flag, False)):
            results.append(
                _not_run(
                    module_name,
                    f"{module_name} is disabled in configs/default.yaml",
                )
            )
        else:
            results.append(
                execute(
                    module_name,
                    lambda module_name=module_name: safe_run(
                        _pretrained_module(module_name, config.models),
                        image,
                        context,
                    ),
                )
            )
    known_types = {item.value for item in DocType}
    detected_type = str(ocr_details.get("document_type") or "")
    if document_type in known_types and document_type != "other":
        selected_doc_type = DocType(document_type)
    elif detected_type in known_types:
        selected_doc_type = DocType(detected_type)
    else:
        selected_doc_type = DocType.OTHER
    report = fuse_results(
        results,
        doc_type=selected_doc_type,
        weights=config.fusion.get("weights", {}),
        minimum_evidence_coverage=float(
            config.fusion.get("minimum_evidence_coverage", 0.35)
        ),
        **calibrated_thresholds(),
    )
    if progress_callback is not None:
        progress_callback("fusion", "completed")
    return report


def _run_stage(
    callback: Callable[[str, str], None] | None,
    stage: str,
    operation: Callable[[], ModuleResult],
) -> ModuleResult:
    """Run a stage and emit its completion event."""
    result = operation()
    if callback is not None:
        callback(stage, "completed")
    return result
