"""Dataset manifest schema and CSV/JSONL persistence."""

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

DOC_TYPES = {"aadhaar", "pan", "passport", "driving_licence", "other"}
LABELS = {"genuine", "forged"}
ATTACK_TYPES = {
    "none",
    "quality",
    "text_replace",
    "photo_replace",
    "copy_move",
    "splice",
    "inpaint_classical",
    "other",
    "presentation",
    "ai_edit",
}
REQUIRED_COLUMNS = ("path", "doc_type", "label", "attack_type", "source", "mask_path", "split")


@dataclass(frozen=True)
class ManifestRecord:
    """One document image and its supervision metadata."""

    path: str
    doc_type: str
    label: str
    attack_type: str
    source: str
    mask_path: str = ""
    split: str = ""
    group_id: str = ""
    device: str = ""
    condition: str = ""
    lighting: str = ""
    distance: str = ""
    location: str = ""
    fraud_pattern: str = ""
    seed: str = ""

    def __post_init__(self) -> None:
        if self.doc_type not in DOC_TYPES:
            raise ValueError(f"unsupported doc_type: {self.doc_type}")
        if self.label not in LABELS:
            raise ValueError(f"unsupported label: {self.label}")
        if self.attack_type not in ATTACK_TYPES:
            raise ValueError(f"unsupported attack_type: {self.attack_type}")
        if self.source not in {"synthetic", "real"}:
            raise ValueError(f"unsupported source: {self.source}")

    def to_dict(self) -> dict[str, str]:
        """Return a CSV/JSONL-compatible mapping."""
        return asdict(self)


def read_manifest(path: str | Path) -> list[ManifestRecord]:
    """Read and validate a CSV or JSONL manifest."""
    manifest_path = Path(path)
    if manifest_path.suffix.lower() == ".jsonl":
        rows = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line
        ]
    else:
        with manifest_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    return [
        ManifestRecord(**{key: row.get(key, "") for key in ManifestRecord.__dataclass_fields__})
        for row in rows
    ]


def write_manifest(records: list[ManifestRecord], path: str | Path) -> None:
    """Write records as CSV or JSONL based on the output suffix."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = [record.to_dict() for record in records]
    if output.suffix.lower() == ".jsonl":
        output.write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
        )
        return
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ManifestRecord.__dataclass_fields__))
        writer.writeheader()
        writer.writerows(rows)
