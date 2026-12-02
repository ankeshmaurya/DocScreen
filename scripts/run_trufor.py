"""Run TruFor on one image and save a localization overlay."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from docscreen.forensics.trufor_module import TruForModule
from docscreen.preprocessing import load_image


def run(
    image_path: Path,
    output_path: Path,
    *,
    weights_path: Path = Path("weights/trufor/trufor.pth"),
    repo_path: Path | None = None,
    max_image_side: int = 1600,
) -> None:
    """Run TruFor and save an RGB heatmap overlay."""
    image = load_image(image_path)
    result = TruForModule(
        weights_path,
        repo_path=repo_path,
        max_image_side=max_image_side,
    ).run(image, {})
    if not result.available or result.heatmap is None:
        raise RuntimeError("; ".join(result.reasons))
    heatmap = np.uint8(np.clip(result.heatmap, 0.0, 1.0) * 255)
    colour = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), 0.65, colour, 0.35, 0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), overlay):
        raise OSError(f"could not write overlay to {output_path}")
    print(f"score={result.score:.4f} confidence={result.confidence:.4f}")
    print(f"overlay written to {output_path}")


def main() -> None:
    """Parse paths and run the single-image TruFor command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("weights/trufor/trufor.pth"))
    parser.add_argument("--repo", type=Path, default=None)
    parser.add_argument("--max-image-side", type=int, default=1600)
    args = parser.parse_args()
    run(
        args.image,
        args.output,
        weights_path=args.weights,
        repo_path=args.repo,
        max_image_side=args.max_image_side,
    )


if __name__ == "__main__":
    main()
