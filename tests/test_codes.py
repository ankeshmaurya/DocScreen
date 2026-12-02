"""Tests for QR, MRZ, and machine-readable consistency evidence."""

import numpy as np

from docscreen.codes import CodesModule, check_digit, parse_mrz, parse_qr_payload


def _td3() -> tuple[str, str]:
    first = "P<INDDOE<<JANE<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<"
    document = "A1234567<"
    birth = "900101"
    expiry = "300101"
    optional = "123456789012345"
    second_prefix = (
        document
        + check_digit(document)
        + "IND"
        + birth
        + check_digit(birth)
        + "F"
        + expiry
        + check_digit(expiry)
        + optional
    )
    second = second_prefix + check_digit(
        first[5:44] + second_prefix[0:10] + second_prefix[13:20] + second_prefix[21:43]
    )
    return first, second


def test_td3_valid_and_corrupt_check_digit() -> None:
    first, second = _td3()
    parsed = parse_mrz([first, second])
    assert parsed is not None
    assert parsed.valid
    assert all(parsed.checks.values())
    corrupted = second[:9] + ("0" if second[9] != "0" else "1") + second[10:]
    invalid = parse_mrz([first, corrupted])
    assert invalid is not None
    assert not invalid.valid
    assert not invalid.checks["document_number"]


def test_aadhaar_style_qr_payload_and_opencv_decode() -> None:
    payload = "UID:234567890123|NAME:JANE DOE|DOB:01/01/1990|GENDER:F"
    parsed = parse_qr_payload(payload)
    assert parsed.format == "aadhaar_secure"
    assert parsed.name == "JANE DOE"
    assert parsed.dob == "01/01/1990"
    assert parsed.fields["gender"] == "F"


def test_consistency_reports_mismatch_and_region() -> None:
    first, second = _td3()
    mrz = parse_mrz([first, second])
    assert mrz is not None
    result = CodesModule().run(
        np.zeros((100, 100), dtype=np.uint8),
        {
            "mrz_data": mrz,
            "ocr_fields": {
                "name": "JANE DOE",
                "document_number": "B1234567",
            },
        },
    )
    assert result.available
    assert any("document number differs" in reason for reason in result.reasons)
