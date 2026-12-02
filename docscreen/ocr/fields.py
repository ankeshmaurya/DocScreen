"""Document field extraction using OCR text and spatial heuristics.

Extraction is best-effort: every value is read from OCR text, never inferred, and a field
that cannot be found stays empty. OCR on small or noisy images makes mistakes, so reviewers
should compare extracted values with the image.
"""

import re
from dataclasses import dataclass, field

from docscreen.core.schemas import DocType, Region
from docscreen.ocr.engine import OCRDetection

_STOP_WORDS = {
    "INCOME", "TAX", "DEPARTMENT", "GOVT", "GOVERNMENT", "INDIA", "OF", "PERMANENT", "ACCOUNT",
    "NUMBER", "SIGNATURE", "FATHER", "FATHERS", "NAME", "DATE", "BIRTH", "CARD", "UNION",
    "REPUBLIC", "PASSPORT", "DRIVING", "LICENCE", "LICENSE", "AADHAAR", "ADDRESS", "DOB",
    "GENDER", "MALE", "FEMALE", "VALID", "EXPIRY", "SIGN", "THE", "AND", "YEAR", "SIGNATURE",
}
_LABEL_STOP = {
    "DOB", "DATE", "FATHER", "GENDER", "SEX", "PAN", "AADHAAR", "ADDRESS", "DL", "PASSPORT",
    "VALID", "EXPIRY", "PERMANENT", "ACCOUNT", "YEAR", "YOB", "SIGNATURE", "AGE", "NAME", "SURNAME",
}
_DATE = r"\d{1,2}\s?[/\-.]\s?\d{1,2}\s?[/\-.]\s?\d{4}"
_TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G"}
_TO_DIGIT = {"O": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "Q": "0"}


@dataclass
class ExtractedFields:
    """Normalized fields extracted from an identity document."""

    name: str | None = None
    father_name: str | None = None
    dob: str | None = None
    yob: str | None = None
    gender: str | None = None
    document_number: str | None = None
    expiry: str | None = None
    address: str | None = None
    age: int | None = None
    regions: dict[str, Region] = field(default_factory=dict)


def extract_fields(
    text: str, doc_type: DocType | str, detections: tuple[OCRDetection, ...] = ()
) -> ExtractedFields:
    """Extract common identity fields with label-relative OCR geometry."""
    kind = str(getattr(doc_type, "value", doc_type))
    fields = ExtractedFields()
    value = " ".join(text.split())
    fields.dob = _normalise_date(_match(value, _DATE))
    fields.yob = _label_value(value, r"(?:YEAR OF BIRTH|YOB)\s*[:\-]?\s*((?:19|20)\d{2})") or (
        fields.dob[-4:] if fields.dob else None
    )
    fields.gender = _gender(value)
    fields.document_number = _document_number(value, kind)
    fields.expiry = _normalise_date(
        _label_value(value, rf"(?:EXPIRY|VALID(?:ITY)?(?: UNTIL| TILL)?)\s*[:\-]?\s*({_DATE})")
    )
    fields.address = _label_value(
        value, r"ADDRESS\s*[:\-]?\s*(.{8,120}?)(?=\s+(?:DOB|DATE|GENDER|SEX|PIN)\b|$)"
    )
    age = _label_value(value, r"\bAGE\s*[:\-]?\s*(\d{1,3})\b")
    fields.age = int(age) if age else None
    fields.name, fields.father_name = _names(value, kind, detections)
    if detections:
        fields.regions = _regions_for_matches(value, fields, detections)
    return fields


def _names(
    value: str, kind: str, detections: tuple[OCRDetection, ...]
) -> tuple[str | None, str | None]:
    name = None
    for label in re.finditer(r"(?:NAME|SURNAME)\s*[:\-]?\s*", value, re.I):
        if re.search(r"(?:FATHER|HUSBAND|MOTHER)(?:'S)?\s*$", value[: label.start()], re.I):
            continue
        tail = re.match(r"[A-Za-z][A-Za-z .'\-]{2,}", value[label.end() :])
        name = _clean_name(tail.group(0)) if tail else None
        if name:
            break
    father = None
    match = re.search(
        r"(?:FATHER|HUSBAND)(?:'S)?\s*NAME\s*[:\-]?\s*([A-Za-z][A-Za-z .'\-]{2,})", value, re.I
    )
    if match:
        father = _clean_name(match.group(1))
    if (name is None or (father is None and kind == "pan")) and detections:
        first, second = _positional_names(detections, kind)
        name = name or first
        father = father or (second if kind == "pan" else None)
    return name, father


def _positional_names(
    detections: tuple[OCRDetection, ...], kind: str
) -> tuple[str | None, str | None]:
    """Use text position when documents print names without labels (for example PAN)."""
    dob_y = None
    candidates = []
    for item in detections:
        top = min(point[1] for point in item.box)
        left = min(point[0] for point in item.box)
        text = item.text.strip()
        if re.search(_DATE, text) and dob_y is None:
            dob_y = top
        words = re.findall(r"[A-Za-z]+", text.upper())
        if (
            item.confidence >= 0.2
            and re.fullmatch(r"[A-Za-z][A-Za-z .'\-]{2,}", text)
            and words
            and not any(word in _STOP_WORDS for word in words)
        ):
            candidates.append((top, left, " ".join(words)))
    candidates.sort()
    if dob_y is not None:
        candidates = [item for item in candidates if item[0] < dob_y]
    names = [item[2] for item in candidates]
    if kind == "pan":
        return (names[0] if names else None, names[1] if len(names) > 1 else None)
    if kind == "aadhaar":
        return (names[-1] if names else None, None)
    return None, None


def _clean_name(raw: str) -> str | None:
    words = []
    for word in raw.split():
        if word.upper().strip(".:") in _LABEL_STOP:
            break
        words.append(word)
    cleaned = " ".join(words).strip(" .-'")
    return cleaned.upper() if len(re.sub(r"[^A-Za-z]", "", cleaned)) >= 3 else None


def _gender(value: str) -> str | None:
    labelled = _label_value(value, r"(?:SEX|GENDER)\s*[:\-/]?\s*(MALE|FEMALE|TRANSGENDER|M|F)\b")
    word = labelled or _match(value, r"\b(MALE|FEMALE|TRANSGENDER)\b")
    if not word:
        return None
    return {"M": "MALE", "F": "FEMALE"}.get(word.upper(), word.upper())


def _document_number(value: str, kind: str) -> str | None:
    patterns = {
        "aadhaar": r"\b[2-9]\d{3}\s?\d{4}\s?\d{4}\b",
        "pan": r"\b[A-Z]{5}\d{4}[A-Z]\b",
        "passport": r"\b[A-Z]\d{7}\b",
        "driving_licence": r"\b[A-Z]{2}[- ]?\d{2}[- ]?\d{4,13}\b",
    }
    exact = _match(value, patterns.get(kind, ""))
    if exact:
        return exact.upper() if kind == "pan" else exact
    if kind == "pan":
        return _tolerant_pan(value)
    return None


def _tolerant_pan(value: str) -> str | None:
    """Find a PAN that OCR misread, fixing look-alike letters and digits by position."""
    for token in re.findall(r"[A-Z0-9]{10,12}", value.upper()):
        for start in range(0, len(token) - 9):
            window = token[start : start + 10]
            fixed = "".join(
                _TO_LETTER.get(char, char) if index < 5 or index == 9 else _TO_DIGIT.get(char, char)
                for index, char in enumerate(window)
            )
            if re.fullmatch(r"[A-Z]{5}\d{4}[A-Z]", fixed):
                return fixed
    return None


def _normalise_date(value: str | None) -> str | None:
    if not value:
        return None
    parts = re.split(r"\s?[/\-.]\s?", value.strip())
    return "/".join(parts) if len(parts) == 3 else value


def _match(text: str, pattern: str) -> str | None:
    if not pattern:
        return None
    match = re.search(pattern, text, re.IGNORECASE)
    return match.group(0) if match else None


def _label_value(text: str, pattern: str) -> str | None:
    match = re.search(pattern, text, re.IGNORECASE)
    return match.group(1).strip() if match else None


def _regions_for_matches(
    text: str, fields: ExtractedFields, detections: tuple[OCRDetection, ...]
) -> dict[str, Region]:
    regions = {}
    for field_name, value in vars(fields).items():
        if field_name == "regions" or value is None or not isinstance(value, (str, int)):
            continue
        target = str(value).replace(" ", "").upper()
        for detection in detections:
            if target and target in detection.text.replace(" ", "").upper():
                xs = [point[0] for point in detection.box]
                ys = [point[1] for point in detection.box]
                regions[field_name] = Region(
                    min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys), 0.8, field_name
                )
                break
    return regions
