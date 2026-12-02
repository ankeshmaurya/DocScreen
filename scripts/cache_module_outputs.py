"""Compute and cache local evidence-module outputs for fusion experiments."""

import argparse
import json
import shutil
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docscreen.codes.module import CodesModule  # noqa: E402
from docscreen.codes.qr import decode_qr  # noqa: E402
from docscreen.core.base import safe_run  # noqa: E402
from docscreen.core.config import load_config  # noqa: E402
from docscreen.core.schemas import EvidenceStatus, ModuleResult  # noqa: E402
from docscreen.data.loaders import _read_image  # noqa: E402
from docscreen.data.manifest import ManifestRecord, read_manifest  # noqa: E402
from docscreen.face.consistency import FaceModule  # noqa: E402
from docscreen.forensics.classical import ClassicalForensicsModule  # noqa: E402
from docscreen.forensics.ngiml_module import NGIMLModule  # noqa: E402
from docscreen.forensics.patch_model import PatchForensicsModule  # noqa: E402
from docscreen.forensics.trufor_module import TruForModule  # noqa: E402
from docscreen.layout import LayoutModule  # noqa: E402
from docscreen.layout.ppdoclayout_module import PPDocLayoutModule  # noqa: E402
from docscreen.metadata import inspect_metadata  # noqa: E402
from docscreen.ocr.engine import EasyOCREngine, PaddleOCREngine  # noqa: E402
from docscreen.ocr.module import OCRModule  # noqa: E402
from docscreen.presentation import PresentationModule  # noqa: E402
from docscreen.quality.module import QualityModule  # noqa: E402


MODULE_NAMES = (
    "quality",
    "patch_forensics",
    "ocr",
    "classical_forensics",
    "layout",
    "codes",
    "face",
    "metadata",
    "presentation",
    "paddleocr",
    "trufor",
    "ngiml",
    "insightface",
    "ppdoclayout",
)


def cache_results(
    results: list[list[ModuleResult]],
    labels: list[int],
    output: str | Path,
    records: list[ManifestRecord] | None = None,
) -> Path:
    """Write cached module rows, labels, and optional record alignment."""
    if len(results) != len(labels):
        raise ValueError("module rows and labels must have the same length")
    if records is not None and len(records) != len(results):
        raise ValueError("records and module rows must have the same length")
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "labels": labels,
        "rows": [[result.to_dict() for result in row] for row in results],
    }
    if records is not None:
        payload["records"] = [record.to_dict() for record in records]
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def cache_manifest(
    manifest: str | Path,
    output: str | Path,
    *,
    confirm_mock_captures: bool = False,
    accept_midv_license: bool = False,
) -> Path:
    """Run each local module once per unique image and persist compact outputs."""
    records = [
        replace(record, path=str(Path(record.path).resolve()))
        for record in read_manifest(manifest)
    ]
    if not records:
        raise ValueError(f"manifest contains no records: {manifest}")
    if any(record.source == "real" for record in records) and not confirm_mock_captures:
        raise ValueError(
            "pass --confirm-mock-captures only after verifying that real rows contain "
            "permitted mock documents"
        )
    has_midv = any(
        record.location.casefold().replace("_", "-") in {"midv2020", "midv-2020"}
        for record in records
    )
    if has_midv and not accept_midv_license:
        raise ValueError("review and accept the MIDV-2020 release licence first")
    missing = [record.path for record in records if not Path(record.path).is_file()]
    if missing:
        raise FileNotFoundError(f"manifest image paths do not exist: {missing[:5]}")

    quality = QualityModule()
    patch = PatchForensicsModule()
    ocr = OCRModule(EasyOCREngine(download_enabled=False))
    config = load_config()
    enabled_models = config.models.get("enabled", {})
    enabled_models = enabled_models if isinstance(enabled_models, dict) else {}
    model_weights = config.models.get("weights", {})
    model_weights = model_weights if isinstance(model_weights, dict) else {}

    def configured_path(key: str, default: str) -> Path:
        candidate = Path(str(model_weights.get(key, default)))
        return candidate if candidate.is_absolute() else ROOT / candidate

    optional_modules: dict[str, Any] = {}
    for model_name, _config_key in (
        ("trufor", "trufor"),
        ("ngiml", "ngiml"),
        ("paddleocr", "paddleocr"),
        ("insightface", "insightface_buffalo_l"),
        ("ppdoclayout", "pp_doclayoutv3"),
    ):
        if not bool(enabled_models.get(config_key, False)):
            optional_modules[model_name] = None
    if bool(enabled_models.get("trufor", False)):
        optional_modules["trufor"] = TruForModule(
            configured_path("trufor", "weights/trufor/trufor.pth"),
            repo_path=config.models.get("trufor_repo"),
            device="cpu",
        )
    if bool(enabled_models.get("ngiml", False)):
        ngiml_config = config.models.get("ngiml", {})
        ngiml_config = ngiml_config if isinstance(ngiml_config, dict) else {}
        optional_modules["ngiml"] = NGIMLModule(
            configured_path("ngiml", "weights/ngiml/CASIA2-EffNet-42.pt"),
            repo_path=ngiml_config.get("inference_repo"),
            device="cpu",
        )
    if bool(enabled_models.get("paddleocr", False)):
        optional_modules["paddleocr"] = OCRModule(
            PaddleOCREngine(
                languages=tuple(config.ocr.get("languages", ("en",))),
                max_image_side=int(config.ocr.get("max_image_side", 1600)),
                model_name=str(config.ocr.get("model", "PP-OCRv5")),
                device="cpu",
                detection_model_dir=str(
                    configured_path("paddleocr_detection", "weights/paddleocr/det")
                ),
                recognition_model_dir=str(
                    configured_path("paddleocr_recognition", "weights/paddleocr/rec")
                ),
                fallback_to_easyocr=False,
            )
        )
    if bool(enabled_models.get("insightface_buffalo_l", False)):
        optional_modules["insightface"] = FaceModule(
            weights_path=configured_path(
                "insightface_buffalo_l",
                "weights/insightface/models/buffalo_l",
            ),
            min_face_size=int(config.face.get("min_face_size", 32)),
            det_size=tuple(config.face.get("detection_size", (640, 640))),
            use_pretrained=True,
        )
    if bool(enabled_models.get("pp_doclayoutv3", False)):
        optional_modules["ppdoclayout"] = PPDocLayoutModule(
            ROOT / "configs" / "layout_templates",
            weights_path=configured_path(
                "pp_doclayoutv3", "weights/pp_doclayoutv3/model.pdmodel"
            ),
        )
    classical = ClassicalForensicsModule()
    codes = CodesModule()
    presentation = PresentationModule()
    layout_directory = ROOT / "configs" / "layout_templates"
    layout = (
        LayoutModule(layout_directory)
        if layout_directory.is_dir() and any(layout_directory.glob("*.json"))
        else None
    )
    by_path: dict[str, list[ModuleResult]] = {}
    for record in records:
        if record.path in by_path:
            continue
        image = _read_image(Path(record.path))
        context = {
            "document_type": record.doc_type,
            "doc_type": record.doc_type,
            "qr_data": decode_qr(image),
        }
        quality_result = safe_run(quality, image, context)
        ocr_result = safe_run(ocr, image, context)
        context["ocr_result"] = ocr.last_result
        context["ocr_fields"] = ocr_result.details.get("fields")
        patch_result = _rename_result(
            safe_run(patch, image, context), "patch_forensics"
        )
        classical_result = _rename_result(
            safe_run(classical, image, context), "classical_forensics"
        )
        layout_result = (
            safe_run(layout, image, context)
            if layout is not None
            else _unavailable_result("layout", "No local layout templates are installed")
        )
        codes_result = safe_run(codes, image, context)
        face_result = _unavailable_result(
            "face",
            "A paired reference selfie is not part of this evaluation manifest",
        )
        metadata_result = inspect_metadata(record.path)
        screen_capture = "screen" in record.condition.casefold()
        presentation_result = safe_run(
            presentation, image, {"screen_capture": screen_capture}
        )
        row = [
            quality_result,
            patch_result,
            ocr_result,
            classical_result,
            layout_result,
            codes_result,
            face_result,
            metadata_result,
            presentation_result,
        ]
        for model_name, config_key in (
            ("paddleocr", "paddleocr"),
            ("trufor", "trufor"),
            ("ngiml", "ngiml"),
            ("insightface", "insightface_buffalo_l"),
            ("ppdoclayout", "pp_doclayoutv3"),
        ):
            optional = optional_modules[model_name]
            if optional is None:
                optional_result = _unavailable_result(
                    model_name, _disabled_model_reason(model_name)
                )
            else:
                optional_result = _rename_result(
                    safe_run(optional, image, context), model_name
                )
            row.append(optional_result)
        by_path[record.path] = [_compact_result(result) for result in row]

    rows = [by_path[record.path] for record in records]
    path = cache_results(
        rows,
        [int(record.label == "forged") for record in records],
        output,
        records,
    )
    availability = Counter(
        result.name
        for row in rows
        for result in row
        if result.evidence_status is EvidenceStatus.RAN
    )
    print(f"Cached {len(records)} manifest rows ({len(by_path)} unique images) to {path}")
    for name in MODULE_NAMES:
        total = sum(result.name == name for row in rows for result in row)
        print(f"{name}: available for {availability[name]}/{total} rows")
    return path


def _rename_result(result: ModuleResult, name: str) -> ModuleResult:
    """Give independently compared forensics systems distinct feature names."""
    return ModuleResult(
        name,
        result.score,
        result.confidence,
        result.available,
        result.reasons,
        result.regions,
        result.heatmap,
        result.details,
        evidence_status=result.evidence_status,
    )


def _compact_result(result: ModuleResult) -> ModuleResult:
    """Keep only score evidence needed by RQ1, excluding image-sized artifacts."""
    if result.name == "quality" and "quality_result" in result.details:
        details = {"quality_result": result.details["quality_result"]}
    elif result.name == "patch_forensics":
        details = {
            key: result.details[key]
            for key in (
                "detector",
                "trained_on",
                "training_group_ids",
                "training_seeds",
                "seed",
            )
            if key in result.details
        }
    else:
        details = {}
    return ModuleResult(
        result.name,
        result.score,
        result.confidence,
        result.available,
        result.reasons,
        details=details,
        evidence_status=result.evidence_status,
    )


def _unavailable_result(name: str, reason: str) -> ModuleResult:
    """Represent a module that cannot produce valid evidence for this manifest."""
    return ModuleResult(
        name,
        None,
        0.0,
        available=False,
        reasons=[reason],
        evidence_status=EvidenceStatus.NOT_RUN,
    )


def _disabled_model_reason(name: str) -> str:
    """Include the latest local verification reason for a disabled model."""
    status_path = ROOT / "results" / "pretrained_status.md"
    if not status_path.is_file():
        return f"{name} is disabled in configs/default.yaml; verification has not run"
    aliases = {
        "paddleocr": "paddleocr",
        "ppdoclayout": "ppdoclayout",
        "trufor": "trufor",
        "ngiml": "ngiml",
        "insightface": "insightface_buffalo_l",
    }
    for line in status_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            continue
        columns = [column.strip() for column in line.strip("|").split("|")]
        if len(columns) >= 6 and columns[0] == aliases[name]:
            return f"not run: {columns[1]} — {columns[5]}"
    return f"{name} is disabled in configs/default.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path, help="local manifest to process")
    source.add_argument("--input", type=Path, help="copy an existing serialized cache")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--confirm-mock-captures",
        action="store_true",
        help="confirm that real rows contain only permitted mock documents",
    )
    parser.add_argument(
        "--accept-midv-license",
        action="store_true",
        help="confirm acceptance of the local MIDV-2020 release licence",
    )
    args = parser.parse_args()
    if args.manifest is not None:
        cache_manifest(
            args.manifest,
            args.output,
            confirm_mock_captures=args.confirm_mock_captures,
            accept_midv_license=args.accept_midv_license,
        )
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.input, args.output)
        print(f"Copied cache to {args.output}")


if __name__ == "__main__":
    main()
