"""Benchmark configured OCR engines on the generated demo documents."""

import argparse
import time
from pathlib import Path

from docscreen.core.config import load_config
from docscreen.ocr.doctype import classify_document_type
from docscreen.ocr.engine import create_ocr_engine
from docscreen.ocr.fields import extract_fields
from docscreen.ocr.validators import validate_pan
from docscreen.preprocessing import load_image

EXPECTED_DOCUMENT_NUMBER = "ABCDE1234F"


def _demo_images(root: Path) -> list[Path]:
    """Return demo document paths, creating samples when needed."""
    demo = root / "data" / "demo"
    if not (demo / "genuine.png").exists():
        from scripts.make_demo_samples import create_samples

        create_samples(root)
    return [
        path
        for path in sorted(demo.glob("*.png"))
        if not path.stem.endswith("_mask")
    ]


def benchmark_engine(root: Path, engine_name: str) -> tuple[float, float, float]:
    """Return extraction accuracy, average confidence, and seconds per image."""
    config = load_config(root / "configs" / "default.yaml")
    engine_config = dict(config["ocr"])
    engine_config["engine"] = engine_name
    engine = create_ocr_engine({"ocr": engine_config})
    images = _demo_images(root)
    extracted_count = 0
    confidence_total = 0.0
    started = time.perf_counter()
    for image_path in images:
        result = engine.read(load_image(image_path))
        confidence_total += result.confidence
        doc_type = classify_document_type(result.text)
        fields = extract_fields(result.text, doc_type, result.detections)
        valid, _ = validate_pan(fields.document_number or "")
        extracted_count += int(
            doc_type.value == "pan"
            and fields.document_number == EXPECTED_DOCUMENT_NUMBER
            and valid
        )
    elapsed = time.perf_counter() - started
    count = len(images)
    return extracted_count / count, confidence_total / count, elapsed / count


def main() -> None:
    """Run both OCR engines and print comparable metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).parents[1])
    args = parser.parse_args()
    print("engine,field_extraction_accuracy,average_confidence,seconds_per_image")
    for engine_name in ("easyocr", "paddleocr"):
        accuracy, confidence, seconds = benchmark_engine(args.root, engine_name)
        print(f"{engine_name},{accuracy:.4f},{confidence:.4f},{seconds:.4f}")


if __name__ == "__main__":
    main()
