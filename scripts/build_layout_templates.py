"""Build normalized document layout templates from genuine annotations."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from docscreen.data.manifest import read_manifest
from docscreen.layout import build_template, save_template


def _annotation_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations",
        type=Path,
        required=True,
        help="JSONL with path, width, height, and element boxes",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--manifest", type=Path, help="optional manifest used to filter genuine samples"
    )
    args = parser.parse_args()
    allowed = None
    if args.manifest:
        allowed = {
            str(Path(record.path).resolve())
            for record in read_manifest(args.manifest)
            if record.label == "genuine"
        }
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in _annotation_rows(args.annotations):
        if allowed is not None and str(Path(row["path"]).resolve()) not in allowed:
            continue
        grouped[str(row["doc_type"]).lower()].append(row)
    for doc_type, samples in grouped.items():
        save_template(
            build_template(samples, doc_type=doc_type), args.output_dir / f"{doc_type}.json"
        )


if __name__ == "__main__":
    main()
