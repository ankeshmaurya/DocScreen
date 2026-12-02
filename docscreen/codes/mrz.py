"""ICAO 9303 TD1 and TD3 machine-readable-zone parsing."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class MRZData:
    """Parsed MRZ fields and check-digit validation results."""

    document_type: str
    issuing_state: str
    document_number: str
    nationality: str
    name: str
    date_of_birth: str
    sex: str
    expiry_date: str
    optional_data: str = ""
    checks: dict[str, bool] = field(default_factory=dict)
    lines: tuple[str, ...] = ()
    valid: bool = False
    regions: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)


def parse_mrz(text: str | list[str] | tuple[str, ...]) -> MRZData | None:
    """Parse a TD1 (3x30) or TD3 (2x44) MRZ and verify all check digits."""
    lines = _clean_lines(text)
    if len(lines) == 2 and all(len(line) == 44 for line in lines):
        return _parse_td3(lines)
    if len(lines) == 3 and all(len(line) == 30 for line in lines):
        return _parse_td1(lines)
    return None


def check_digit(value: str) -> str:
    """Return the ICAO 9303 check digit for a field."""
    weights = (7, 3, 1)
    total = sum(_value(char) * weights[index % 3] for index, char in enumerate(value))
    return str(total % 10)


def _parse_td3(lines: list[str]) -> MRZData:
    first, second = lines
    document_number = second[0:9]
    document_check = second[9]
    birth = second[13:19]
    birth_check = second[19]
    expiry = second[21:27]
    expiry_check = second[27]
    optional = second[28:43]
    composite_value = first[5:44] + second[0:10] + second[13:20] + second[21:43]
    checks = {
        "document_number": check_digit(document_number) == document_check,
        "date_of_birth": check_digit(birth) == birth_check,
        "expiry_date": check_digit(expiry) == expiry_check,
        "composite": check_digit(composite_value) == second[43],
    }
    return MRZData(
        "P",
        first[2:5],
        document_number.replace("<", ""),
        second[10:13],
        _name(first[5:44]),
        birth,
        second[20],
        expiry,
        optional,
        checks,
        tuple(lines),
        all(checks.values()),
    )


def _parse_td1(lines: list[str]) -> MRZData:
    first, second, third = lines
    document_number = first[5:14]
    document_check = first[14]
    optional = first[15:30] + second[18:29]
    birth = second[0:6]
    birth_check = second[6]
    expiry = second[8:14]
    expiry_check = second[14]
    composite_value = first[5:30] + second[0:7] + second[8:15] + second[18:29]
    checks = {
        "document_number": check_digit(document_number) == document_check,
        "date_of_birth": check_digit(birth) == birth_check,
        "expiry_date": check_digit(expiry) == expiry_check,
        "composite": check_digit(composite_value) == second[29],
    }
    return MRZData(
        first[0],
        first[2:5],
        document_number.replace("<", ""),
        second[15:18],
        _name(third),
        birth,
        second[7],
        expiry,
        optional,
        checks,
        tuple(lines),
        all(checks.values()),
    )


def _clean_lines(text: str | list[str] | tuple[str, ...]) -> list[str]:
    values = text if isinstance(text, (list, tuple)) else re.split(r"[\r\n]+", text)
    return [
        re.sub(r"\s+", "", value).upper().replace("«", "<") for value in values if value.strip()
    ]


def _name(value: str) -> str:
    return value.replace("<", " ").strip()


def _value(char: str) -> int:
    if char == "<":
        return 0
    if char.isdigit():
        return int(char)
    return ord(char) - ord("A") + 10
