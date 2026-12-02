"""Build a manifest from local IDNet or MIDV-2020 folders."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docscreen.data.adapters import IDNetAdapter, MIDV2020Adapter  # noqa: E402
from docscreen.data.manifest import write_manifest  # noqa: E402


def main() -> None:
    """Parse arguments and write the manifest."""
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("output")
    parser.add_argument("--dataset", choices=("idnet", "midv2020"), default="idnet")
    parser.add_argument(
        "--layout",
        help=(
            "explicit legacy folder layout (genuine=...,forged=...,masks=...); "
            "metadata is preferred"
        ),
    )
    parser.add_argument("--source", choices=("synthetic", "real"), default="real")
    parser.add_argument("--max-images-per-class", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.dataset == "midv2020":
        records = MIDV2020Adapter().build(args.root)
    else:
        layout = (
            dict(item.split("=", 1) for item in args.layout.split(",")) if args.layout else None
        )
        records = IDNetAdapter(
            layout,
            max_images_per_class=args.max_images_per_class,
            seed=args.seed,
        ).build(args.root, args.source)
    write_manifest(records, args.output)


if __name__ == "__main__":
    main()
