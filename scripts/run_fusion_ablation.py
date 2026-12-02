"""Train LightGBM fusion and run configurable single-module ablations."""

import argparse

from docscreen.experiments.fusion_ablation import run_fusion_ablation
from docscreen.fusion.features import DEFAULT_MODULES


def main() -> None:
    """Parse cached-output paths and run fusion ablations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Cached ModuleResult JSON")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument(
        "--ablate",
        action="append",
        choices=DEFAULT_MODULES,
        help="Module to remove; repeat to select a subset (default: all)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = run_fusion_ablation(
        args.input,
        output_dir=args.output_dir,
        ablations=tuple(args.ablate) if args.ablate else None,
        seed=args.seed,
    )
    print(f"Fusion ablation results written to {result}")


if __name__ == "__main__":
    main()
