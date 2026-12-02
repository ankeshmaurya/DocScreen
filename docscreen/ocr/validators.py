"""Identity document field validators."""

import re
from datetime import date, datetime

PAN_PATTERN = re.compile(r"^[A-Z]{5}\d{4}[A-Z]$")
PASSPORT_PATTERN = re.compile(r"^[A-Z][0-9]{7}$")
DL_PATTERN = re.compile(r"^[A-Z]{2}[- ]?[0-9]{2}[- ]?[0-9]{4,13}$")


def validate_aadhaar(value: str) -> tuple[bool, str]:
    """Validate Aadhaar length, prefix, and Verhoeff checksum."""
    digits = re.sub(r"\s+", "", value)
    if not re.fullmatch(r"\d{12}", digits) or digits[0] in "01":
        return False, "Aadhaar must contain 12 digits and cannot start with 0 or 1"
    valid = verhoeff_check(digits)
    return valid, "" if valid else "Aadhaar Verhoeff checksum is invalid"


_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def verhoeff_check(number: str) -> bool:
    """Return whether a numeric string passes the Verhoeff checksum.

    Uses the standard multiplication table and all eight permutation rows, so
    genuine numbers such as 2363 and 758722 validate correctly.
    """
    if not number or not number.isdigit():
        return False
    checksum = 0
    for index, digit in enumerate(reversed(number)):
        checksum = _VERHOEFF_D[checksum][_VERHOEFF_P[index % 8][int(digit)]]
    return checksum == 0


def validate_pan(value: str, surname_initial: str | None = None) -> tuple[bool, list[str]]:
    """Validate PAN shape, holder-type character, and optional surname initial."""
    pan = value.replace(" ", "").upper()
    errors = []
    if not PAN_PATTERN.fullmatch(pan):
        return False, ["PAN must match AAAAA9999A"]
    if pan[3] not in "ABCFGLJPT":
        errors.append("PAN fourth character is not a valid holder type")
    if surname_initial and pan[4] != surname_initial.upper()[0]:
        errors.append("PAN fifth character does not match the surname initial")
    return not errors, errors


def validate_passport(value: str) -> tuple[bool, str]:
    """Validate Indian-style passport number format."""
    return bool(
        PASSPORT_PATTERN.fullmatch(value.replace(" ", "").upper())
    ), "Passport must match one letter followed by seven digits"


def validate_driving_licence(value: str) -> tuple[bool, str]:
    """Validate a state-coded driving licence number."""
    return bool(
        DL_PATTERN.fullmatch(value.replace(" ", "").upper())
    ), "Driving licence format is invalid"


def parse_date(value: str) -> date | None:
    """Parse common document date formats."""
    for pattern in ("%d/%m/%Y", "%d-%m-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, pattern).date()
        except ValueError:
            continue
    return None


def validate_dates(
    dob: str | None = None,
    expiry: str | None = None,
    age: int | None = None,
    yob: str | None = None,
    today: date | None = None,
) -> list[str]:
    """Validate date existence, future dates, expiry, age, and year consistency."""
    current = today or date.today()
    errors = []
    birth = parse_date(dob) if dob else None
    expiration = parse_date(expiry) if expiry else None
    if dob and birth is None:
        errors.append("date of birth is invalid")
    if expiry and expiration is None:
        errors.append("expiry date is invalid")
    if birth and birth > current:
        errors.append("date of birth cannot be in the future")
    if expiration and expiration < current:
        errors.append("document expiry date is in the past")
    if (
        birth
        and age is not None
        and current.year - birth.year - ((current.month, current.day) < (birth.month, birth.day))
        != age
    ):
        errors.append("age is inconsistent with date of birth")
    if birth and yob and int(yob) != birth.year:
        errors.append("year of birth is inconsistent with date of birth")
    return errors


def validate_fields(fields: object) -> list[str]:
    """Apply validators to an ExtractedFields-like object."""
    errors = []
    document_number = getattr(fields, "document_number", None)
    if document_number:
        if (
            len(re.sub(r"\s+", "", document_number)) == 12
            and document_number.replace(" ", "").isdigit()
        ):
            valid, reason = validate_aadhaar(document_number)
            if not valid:
                errors.append(reason)
        elif PAN_PATTERN.fullmatch(document_number.replace(" ", "").upper()):
            valid, reasons = validate_pan(document_number, getattr(fields, "name", None))
            if not valid:
                errors.extend(reasons)
        elif not PASSPORT_PATTERN.fullmatch(document_number.replace(" ", "").upper()):
            valid, reason = validate_driving_licence(document_number)
            if not valid:
                errors.append(reason)
    errors.extend(
        validate_dates(
            getattr(fields, "dob", None),
            getattr(fields, "expiry", None),
            getattr(fields, "age", None),
            getattr(fields, "yob", None),
        )
    )
    return errors


_SOFT_MARKERS = ("surname initial",)


def is_soft_failure(message: str) -> bool:
    """Whether a rule message is advisory (for example name-initial conventions)."""
    return any(marker in message.lower() for marker in _SOFT_MARKERS)


def _check(rule: str, passed: bool, detail: str, soft: bool = False) -> dict[str, object]:
    return {"rule": rule, "passed": passed, "detail": detail, "soft": soft}


def field_checks(fields: object) -> dict[str, list[dict[str, object]]]:
    """Return per-field rule results so each extracted field gets its own status."""
    checks: dict[str, list[dict[str, object]]] = {}
    number = getattr(fields, "document_number", None)
    if number:
        compact = re.sub(r"\s+", "", number).upper()
        rows: list[dict[str, object]] = []
        if compact.isdigit() and len(compact) == 12:
            valid, reason = validate_aadhaar(compact)
            rows.append(_check("Aadhaar checksum (Verhoeff)", valid, "Valid" if valid else reason))
        elif PAN_PATTERN.fullmatch(compact):
            rows.append(_check("PAN format AAAAA9999A", True, "Matches the PAN format"))
            holder_ok = compact[3] in "ABCFGLJPT"
            rows.append(
                _check("PAN holder type (4th letter)", holder_ok, "Valid" if holder_ok else "Not a valid holder type")
            )
            name = getattr(fields, "name", None)
            if name:
                words = [word for word in re.split(r"[^A-Za-z]+", name) if word]
                initials = {word[0].upper() for word in words}
                if initials:
                    match = compact[4] in initials
                    rows.append(
                        _check(
                            "PAN 5th letter vs name initial",
                            match,
                            "Matches a name initial"
                            if match
                            else "Does not match a name initial; naming conventions vary",
                            soft=True,
                        )
                    )
        elif PASSPORT_PATTERN.fullmatch(compact):
            rows.append(_check("Passport number format", True, "Matches the passport format"))
        elif DL_PATTERN.fullmatch(compact):
            rows.append(_check("Driving licence format", True, "Matches a state-coded licence number"))
        else:
            rows.append(_check("Document number format", False, "Not a recognised ID number format; OCR may have misread it", soft=True))
        checks["document_number"] = rows
    dob = getattr(fields, "dob", None)
    if dob:
        errors = validate_dates(dob=dob)
        checks["dob"] = [_check("Date of birth is a real date", not errors, "Valid" if not errors else "; ".join(errors))]
    expiry = getattr(fields, "expiry", None)
    if expiry:
        errors = validate_dates(expiry=expiry)
        checks["expiry"] = [_check("Document has not expired", not errors, "Valid" if not errors else "; ".join(errors))]
    yob = getattr(fields, "yob", None)
    if yob and dob:
        errors = validate_dates(dob=dob, yob=yob)
        checks["yob"] = [_check("Year matches date of birth", not errors, "Consistent" if not errors else "; ".join(errors))]
    return checks
