"""Add real captures of MOCK identity documents to a manifest.

Expected file naming (see docs/real_capture_protocol.md):

    <doc_type>_<docid>_<label>_<attack>_<condition>.jpg
    e.g. pan_007_genuine_none_dimlight.jpg
         pan_007_forged_text_replace_glare.jpg

``docid`` groups every capture of the same physical mock card, so all captures of one
card stay in the same train/test split. Only synthetic or self-printed mock documents
may be used; never photograph real people's identity documents.
"""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docscreen.data.manifest import (  # noqa: E402
    ATTACK_TYPES,
    DOC_TYPES,
    ManifestRecord,
    read_manifest,
    write_manifest,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
CAPTURE_METADATA_FIELDS = ("device", "condition", "lighting", "distance")


def parse_name(path: Path, *, card_id: str = "") -> ManifestRecord:
    """Parse one file name into a manifest record."""
    parts = path.stem.split("_")
    for size in (2, 1):
        doc_type = "_".join(parts[:size])
        if doc_type in DOC_TYPES:
            rest = parts[size:]
            break
    else:
        raise ValueError(f"{path.name}: unknown document type prefix")
    if len(rest) < 4:
        raise ValueError(f"{path.name}: expected <doc_type>_<docid>_<label>_<attack>_<condition>")
    docid, label = rest[0], rest[1]
    attack = "_".join(rest[2:-1])
    if attack not in ATTACK_TYPES:
        raise ValueError(f"{path.name}: unknown attack '{attack}'")
    return ManifestRecord(
        path=str(path),
        doc_type=doc_type,
        label=label,
        attack_type=attack,
        source="real",
        group_id=f"real-{doc_type}-{card_id or docid}",
        location="self_capture",
    )


def _metadata_key(row: dict[str, str]) -> str:
    lowered = {key.strip().lower(): value.strip() for key, value in row.items() if key}
    for field in ("filename", "path"):
        if lowered.get(field):
            return lowered[field].replace("\\", "/")
    raise ValueError("capture metadata CSV needs a filename or path column")


def _read_capture_metadata(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: capture metadata CSV has no header")
        normalized = {name.strip().lower() for name in reader.fieldnames}
        missing = set(CAPTURE_METADATA_FIELDS) - normalized
        if missing:
            raise ValueError(f"{path}: missing metadata columns: {', '.join(sorted(missing))}")
        rows: dict[str, dict[str, str]] = {}
        for row in reader:
            normalized_row = {
                name.strip().lower(): (value or "").strip() for name, value in row.items() if name
            }
            key = _metadata_key(normalized_row)
            values = {name: normalized_row.get(name, "") for name in CAPTURE_METADATA_FIELDS}
            if not all(values.values()):
                raise ValueError(f"{path}: incomplete capture metadata for {key}")
            values["card_id"] = normalized_row.get("card_id", "")
            if key in rows:
                raise ValueError(f"{path}: duplicate metadata entry for {key}")
            rows[key] = values
    return rows


def ingest(
    folder: str | Path,
    manifest: str | Path,
    metadata_csv: str | Path | None = None,
) -> int:
    """Add local mock-card captures and optional capture metadata to a manifest."""
    image_folder = Path(folder)
    manifest_path = Path(manifest)
    if not image_folder.is_dir():
        raise FileNotFoundError(f"real-capture folder does not exist: {image_folder}")
    records = read_manifest(manifest_path) if manifest_path.exists() else []
    known = {Path(record.path).resolve() for record in records}
    capture_metadata = _read_capture_metadata(Path(metadata_csv)) if metadata_csv else {}
    matched_metadata: set[str] = set()
    added = 0

    for path in sorted(image_folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        resolved = path.resolve()
        metadata: dict[str, str] = {}
        if metadata_csv is not None:
            try:
                relative = path.relative_to(image_folder).as_posix()
            except ValueError:
                relative = path.name
            key = relative if relative in capture_metadata else path.name
            if key not in capture_metadata:
                raise ValueError(f"{path}: no row in capture metadata CSV")
            metadata = capture_metadata[key]
            matched_metadata.add(key)
        if resolved in known:
            continue
        record = parse_name(path, card_id=metadata.get("card_id", ""))
        records.append(
            ManifestRecord(
                path=record.path,
                doc_type=record.doc_type,
                label=record.label,
                attack_type=record.attack_type,
                source="real",
                group_id=record.group_id,
                device=metadata.get("device", ""),
                condition=metadata.get("condition", ""),
                lighting=metadata.get("lighting", ""),
                distance=metadata.get("distance", ""),
                location=record.location,
            )
        )
        added += 1

    unused = set(capture_metadata) - matched_metadata
    if unused:
        raise ValueError(f"capture metadata has no matching images: {sorted(unused)}")
    write_manifest(records, manifest_path)
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("data/real"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        help="CSV with filename, device, condition, lighting, and distance columns",
    )
    args = parser.parse_args()
    added = ingest(args.folder, args.manifest, args.metadata_csv)
    records = read_manifest(args.manifest)
    print(f"Added {added} real captures; manifest now has {len(records)} rows")


if __name__ == "__main__":
    main()
