"""QR, MRZ, and machine-readable consistency verification."""

from docscreen.codes.consistency import compare_code_fields
from docscreen.codes.module import CodesModule, assess_codes
from docscreen.codes.mrz import MRZData, check_digit, parse_mrz
from docscreen.codes.qr import QRData, decode_qr, parse_qr_payload
from docscreen.codes.verification import verify_code

__all__ = [
    "CodesModule",
    "MRZData",
    "QRData",
    "assess_codes",
    "check_digit",
    "compare_code_fields",
    "decode_qr",
    "parse_mrz",
    "parse_qr_payload",
    "verify_code",
]
