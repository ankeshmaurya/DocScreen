"""Load optional local pretrained models and smoke-test them on synthetic demos."""

from __future__ import annotations

import ctypes
import os
import re
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "default.yaml"
OUTPUT_PATH = ROOT / "results" / "pretrained_status.md"
DEMO_IMAGES = (
    ROOT / "data" / "demo" / "genuine.png",
    ROOT / "data" / "demo" / "splice.png",
    ROOT / "data" / "demo" / "photo_replaced.png",
)
MODEL_FLAGS = {
    "paddleocr": "paddleocr",
    "ppdoclayout": "pp_doclayoutv3",
    "trufor": "trufor",
    "ngiml": "ngiml",
    "insightface_buffalo_l": "insightface_buffalo_l",
}


def _configured_path(value: object) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else ROOT / path


def _peak_memory_mb() -> float:
    """Return process peak working-set memory, with a portable fallback."""
    if os.name == "nt":
        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(
            handle, ctypes.byref(counters), counters.cb
        ):
            return counters.PeakWorkingSetSize / (1024 * 1024)
    try:
        import psutil

        return float(psutil.Process().memory_info().rss / (1024 * 1024))
    except ImportError:
        if os.name == "nt":
            return float("nan")
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(peak / (1024 if peak > 1024 * 1024 else 1))


def _load_config() -> dict[str, Any]:
    with CONFIG_PATH.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"invalid model configuration in {CONFIG_PATH}")
    return value


def _model_paths(config: dict[str, Any]) -> dict[str, Path]:
    weights = config.get("models", {}).get("weights", {})
    return {
        "paddleocr_detection": _configured_path(
            weights.get("paddleocr_detection", "weights/paddleocr/det")
        ),
        "paddleocr_recognition": _configured_path(
            weights.get("paddleocr_recognition", "weights/paddleocr/rec")
        ),
        "ppdoclayout": _configured_path(
            weights.get("pp_doclayoutv3", "weights/pp_doclayoutv3/model.pdmodel")
        ),
        "trufor": _configured_path(weights.get("trufor", "weights/trufor/trufor.pth")),
        "ngiml": _configured_path(
            weights.get("ngiml", "weights/ngiml/CASIA2-EffNet-42.pt")
        ),
        "insightface_buffalo_l": _configured_path(
            weights.get(
                "insightface_buffalo_l",
                "weights/insightface/models/buffalo_l",
            )
        ),
    }


def _require_demo_images() -> list[np.ndarray]:
    images = []
    for path in DEMO_IMAGES:
        if not path.is_file():
            raise FileNotFoundError(f"synthetic demo image is missing: {path}")
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"could not decode synthetic demo image: {path}")
        images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    return images


def _require_paddle_model(path: Path) -> None:
    if not path.is_dir() or not all(
        (path / filename).is_file()
        for filename in ("inference.yml", "inference.pdmodel", "inference.pdiparams")
    ):
        raise FileNotFoundError(
            f"local PaddleOCR model directory is incomplete: {path}; expected "
            "inference.yml, inference.pdmodel, and inference.pdiparams"
        )


def _require_layout_weights(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"PP-DocLayoutV3 weights are missing: {path}")
    companion = path.with_suffix(".pdiparams")
    if not companion.is_file():
        raise FileNotFoundError(
            f"PP-DocLayoutV3 model parameters are missing: {companion}"
        )


def _verify_paddleocr(
    images: list[np.ndarray], paths: dict[str, Path], config: dict[str, Any]
) -> list[float]:
    _require_paddle_model(paths["paddleocr_detection"])
    _require_paddle_model(paths["paddleocr_recognition"])
    from docscreen.ocr.engine import PaddleOCREngine

    section = config.get("ocr", {})
    engine = PaddleOCREngine(
        languages=tuple(section.get("languages", ["en"])),
        max_image_side=int(section.get("max_image_side", 1600)),
        model_name=str(section.get("model", "PP-OCRv5")),
        device="cpu",
        detection_model_dir=str(paths["paddleocr_detection"]),
        recognition_model_dir=str(paths["paddleocr_recognition"]),
        fallback_to_easyocr=False,
    )
    durations = []
    for image in images:
        start = time.process_time()
        engine.read(image)
        durations.append(time.process_time() - start)
    return durations


def _verify_ppdoclayout(
    images: list[np.ndarray], weights: Path
) -> list[float]:
    _require_layout_weights(weights)
    from docscreen.layout.ppdoclayout_module import PPDocLayoutModule

    module = PPDocLayoutModule({}, weights_path=weights)
    model = module._ensure_model()
    durations = []
    for image in images:
        start = time.process_time()
        detections = module._run_detector(model, image)
        durations.append(time.process_time() - start)
        if not isinstance(detections, list):
            raise RuntimeError("PP-DocLayoutV3 did not return a detection list")
    return durations


def _verify_forensics(
    model_name: str,
    images: list[np.ndarray],
    weights: Path,
    config: dict[str, Any],
) -> list[float]:
    if not weights.is_file():
        raise FileNotFoundError(f"{model_name} weights are missing: {weights}")
    models = config.get("models", {})
    ngiml_config = models.get("ngiml", {})
    if model_name == "trufor":
        import os

        from docscreen.forensics.trufor_module import TruForModule

        repository = models.get("trufor_repo") or os.environ.get("TRUFOR_REPO")
        if not repository:
            raise RuntimeError(
                "official TruFor inference repository is missing; configure "
                "models.trufor_repo or TRUFOR_REPO"
            )
        module = TruForModule(weights, repo_path=repository, device="cpu")
    else:
        from docscreen.forensics.ngiml_module import NGIMLModule

        repository = (
            ngiml_config.get("inference_repo") or os.environ.get("NGIML_REPO")
        )
        module = NGIMLModule(weights, repo_path=repository, device="cpu")
    durations = []
    for image in images:
        start = time.process_time()
        result = module.run(image, {})
        durations.append(time.process_time() - start)
        if not result.available or result.score is None or result.heatmap is None:
            reason = "; ".join(result.reasons) or "model returned no evidence"
            raise RuntimeError(reason)
    return durations


def _verify_insightface(
    images: list[np.ndarray], weights: Path, config: dict[str, Any]
) -> list[float]:
    if not weights.is_dir():
        raise FileNotFoundError(
            f"InsightFace buffalo_l model directory is missing: {weights}; "
            "extract the licensed local buffalo_l model here first"
        )
    expected_files = (
        "1k3d68.onnx",
        "2d106det.onnx",
        "det_10g.onnx",
        "genderage.onnx",
        "w600k_r50.onnx",
    )
    missing = [name for name in expected_files if not (weights / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"InsightFace buffalo_l model files are missing at {weights}: "
            f"{', '.join(missing)}"
        )
    from docscreen.face.consistency import FaceModule

    section = config.get("face", {})
    module = FaceModule(
        weights_path=weights,
        min_face_size=int(section.get("min_face_size", 32)),
        det_size=tuple(section.get("detection_size", (640, 640))),
        use_pretrained=True,
    )
    if module._get_analyzer() is None:
        raise RuntimeError(module._load_error or "InsightFace buffalo_l did not load")
    durations = []
    for image in images:
        start = time.process_time()
        module.run(image, {})
        durations.append(time.process_time() - start)
    return durations


def _run_check(
    name: str,
    images: list[np.ndarray],
    paths: dict[str, Path],
    config: dict[str, Any],
) -> dict[str, Any]:
    start = time.process_time()
    try:
        if name == "paddleocr":
            durations = _verify_paddleocr(images, paths, config)
        elif name == "ppdoclayout":
            durations = _verify_ppdoclayout(images, paths["ppdoclayout"])
        elif name in {"trufor", "ngiml"}:
            durations = _verify_forensics(name, images, paths[name], config)
        else:
            durations = _verify_insightface(
                images, paths["insightface_buffalo_l"], config
            )
        return {
            "model": name,
            "status": "ok",
            "reason": "",
            "seconds_per_image": float(np.mean(durations)),
            "total_cpu_seconds": time.process_time() - start,
            "peak_memory_mb": _peak_memory_mb(),
            "images_tested": len(durations),
        }
    except Exception as error:
        reason = f"{type(error).__name__}: {error}"
        reason = reason.replace(str(ROOT), ".").replace(
            str(ROOT).replace("\\", "/"), "."
        )
        status = "weights missing" if isinstance(error, FileNotFoundError) else "load error"
        return {
            "model": name,
            "status": status,
            "reason": reason,
            "seconds_per_image": None,
            "total_cpu_seconds": time.process_time() - start,
            "peak_memory_mb": _peak_memory_mb(),
            "images_tested": 0,
        }


def _update_enable_flags(rows: list[dict[str, Any]]) -> None:
    text = CONFIG_PATH.read_text(encoding="utf-8")
    for row in rows:
        flag = MODEL_FLAGS[row["model"]]
        enabled = "true" if row["status"] == "ok" else "false"
        pattern = rf"(?m)^(    {re.escape(flag)}:\s*)(true|false)\s*$"
        text, count = re.subn(pattern, rf"\g<1>{enabled}", text, count=1)
        if count != 1:
            raise ValueError(f"could not find models.enabled.{flag} in {CONFIG_PATH}")
    CONFIG_PATH.write_text(text, encoding="utf-8")


def _write_report(rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Pretrained model verification",
        "",
        "Generated by `scripts/verify_pretrained.py` using three procedural synthetic "
        "demo images (`genuine.png`, `splice.png`, and `photo_replaced.png`). "
        "No network downloads are performed.",
        "",
        "| Model | Status | CPU seconds/image | Peak process memory (MB) | Images | Reason |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in rows:
        seconds = (
            f"{row['seconds_per_image']:.3f}"
            if row["seconds_per_image"] is not None
            else "not run"
        )
        reason = row["reason"].replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {row['model']} | {row['status']} | {seconds} | "
            f"{row['peak_memory_mb']:.1f} | {row['images_tested']}/3 | {reason or '—'} |"
        )
    lines += [
        "",
        "A model is enabled only when its weights load and all three local synthetic "
        "smoke inferences complete. Missing or failed models remain disabled; their "
        "CPU time is `not run` and the failure cause is recorded above.",
        "",
    ]
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    config = _load_config()
    images = _require_demo_images()
    paths = _model_paths(config)
    rows = [
        _run_check(name, images, paths, config)
        for name in MODEL_FLAGS
    ]
    _update_enable_flags(rows)
    _write_report(rows)
    for row in rows:
        reason = f" - {row['reason']}" if row["reason"] else ""
        print(f"{row['model']}: {row['status']}{reason}")
    print(f"wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
