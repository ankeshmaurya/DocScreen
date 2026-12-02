"""Create group-safe evaluation manifests under data/splits/."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docscreen.data.manifest import read_manifest  # noqa: E402
from docscreen.data.splits import (  # noqa: E402
    assert_no_group_leakage,
    leave_attack_out,
    leave_document_type_out,
    leave_location_out,
    random_stratified,
    synthetic_train_real_test,
)

PROTOCOLS = ("all", "random", "document_type", "attack", "location", "synthetic_real")


def _safe_name(value: str) -> str:
    return value.replace("/", "_").replace("\\", "_").replace(" ", "_")


def main() -> None:
    """Parse arguments and create a protocol split."""
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest")
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--protocol", choices=PROTOCOLS, default="all")
    parser.add_argument("--held-out")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    records = read_manifest(args.manifest)
    if args.protocol != "all" and args.output:
        outputs = [(args.protocol, args.output, args.held_out)]
    elif args.protocol != "all":
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if args.protocol in {"document_type", "attack", "location"} and not args.held_out:
            parser.error(f"--held-out is required for {args.protocol}")
        suffix = _safe_name(args.held_out) if args.held_out else ""
        names = {
            "random": f"random_seed{args.seed}.csv",
            "document_type": f"leave_document_type_out_{suffix}.csv",
            "attack": f"leave_attack_out_{suffix}.csv",
            "location": f"leave_location_out_{suffix}.csv",
            "synthetic_real": "synthetic_train_real_test.csv",
        }
        outputs = [(args.protocol, args.output_dir / names[args.protocol], args.held_out)]
    else:
        if args.output:
            parser.error("do not pass positional output when --protocol=all")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        outputs = []
        outputs.append(("random", args.output_dir / f"random_seed{args.seed}.csv", None))
        outputs.extend(
            (
                "document_type",
                args.output_dir / f"leave_document_type_out_{_safe_name(doc_type)}.csv",
                doc_type,
            )
            for doc_type in sorted({record.doc_type for record in records})
        )
        outputs.extend(
            ("attack", args.output_dir / f"leave_attack_out_{_safe_name(attack)}.csv", attack)
            for attack in sorted({record.attack_type for record in records} - {"none"})
        )
        locations = sorted({record.location for record in records if record.location})
        outputs.extend(
            (
                "location",
                args.output_dir / f"leave_location_out_{_safe_name(location)}.csv",
                location,
            )
            for location in locations
            if len(locations) > 1
        )
        if {record.source for record in records} == {"synthetic", "real"}:
            outputs.append(
                ("synthetic_real", args.output_dir / "synthetic_train_real_test.csv", None)
            )

    for protocol, destination, held_out in outputs:
        output_path = Path(destination)
        if protocol in {"document_type", "attack", "location"} and not held_out:
            parser.error(f"--held-out is required for {protocol}")
        if protocol == "random":
            random_stratified(records, output_path, args.test_size, args.seed)
        elif protocol == "document_type":
            leave_document_type_out(records, output_path, held_out)
        elif protocol == "attack":
            leave_attack_out(records, output_path, held_out)
        elif protocol == "location":
            leave_location_out(records, output_path, held_out)
        else:
            synthetic_train_real_test(records, output_path)
        assert_no_group_leakage(read_manifest(output_path))
        print(f"Wrote {protocol} split: {output_path}")
    if (
        args.protocol == "all"
        and len({record.location for record in records if record.location}) < 2
    ):
        print("Skipped leave-one-location-out: at least two labelled locations are required.")
    if args.protocol == "all" and {record.source for record in records} != {"synthetic", "real"}:
        print("Skipped synthetic-train/real-test: both source values are required.")


if __name__ == "__main__":
    main()
