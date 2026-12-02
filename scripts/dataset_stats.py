"""Write dataset statistics to JSON."""

import argparse

from docscreen.data.stats import write_statistics


def main() -> None:
    """Parse arguments and write statistics."""
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest")
    parser.add_argument("--output", default="results/dataset_stats.json")
    args = parser.parse_args()
    write_statistics(args.manifest, args.output)


if __name__ == "__main__":
    main()
