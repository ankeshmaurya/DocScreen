"""Run the CPU pretrained-forensics benchmark."""

import argparse

from docscreen.experiments.pretrained_benchmark import run_benchmark


def main() -> None:
    """Parse benchmark paths and run the evaluation."""
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest")
    parser.add_argument("--output-dir", default="results/pretrained_benchmark")
    parser.add_argument("--unet-checkpoint")
    parser.add_argument("--trufor-weights")
    parser.add_argument("--trufor-repo")
    parser.add_argument("--ngiml-weights")
    parser.add_argument("--ngiml-repo")
    parser.add_argument("--paddleocr-detection")
    parser.add_argument("--paddleocr-recognition")
    parser.add_argument("--ppdoclayout-weights")
    parser.add_argument("--insightface-weights")
    parser.add_argument("--include-classical", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = run_benchmark(
        args.manifest,
        output_dir=args.output_dir,
        unet_checkpoint=args.unet_checkpoint,
        trufor_weights=args.trufor_weights,
        trufor_repo=args.trufor_repo,
        ngiml_weights=args.ngiml_weights,
        ngiml_repo=args.ngiml_repo,
        paddleocr_detection=args.paddleocr_detection,
        paddleocr_recognition=args.paddleocr_recognition,
        ppdoclayout_weights=args.ppdoclayout_weights,
        insightface_weights=args.insightface_weights,
        include_classical=args.include_classical,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    print(f"Benchmark results written to {output}")


if __name__ == "__main__":
    main()
