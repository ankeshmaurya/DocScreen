"""Download and cache the OCR models so the demo works without internet.

Run this once, with internet, BEFORE the demo:

    python scripts/warm_models.py
"""

import sys


def main() -> int:
    try:
        import easyocr
    except ImportError:
        print("EasyOCR is not installed. Run: pip install easyocr")
        return 1
    print("Downloading/loading EasyOCR English models (first run can take a few minutes)...")
    easyocr.Reader(["en"], gpu=False)
    print("OK: EasyOCR models are cached. OCR will work offline.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
