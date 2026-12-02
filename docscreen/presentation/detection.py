"""Level 3 presentation-attack detection and optional CNN inference."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from docscreen.core.base import EvidenceModule, timed
from docscreen.core.schemas import ModuleResult


def presentation_features(image: np.ndarray) -> dict[str, float]:
    """Extract moire, glare, bezel, colour-gamut, and print cues."""
    array = _rgb(image)
    gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY).astype(np.float32)
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(gray - gray.mean())))
    height, width = spectrum.shape
    spectrum[height // 2 - 3 : height // 2 + 4, width // 2 - 3 : width // 2 + 4] = 0
    baseline = float(np.median(spectrum) + 1e-6)
    moire = float(np.clip((float(spectrum.max()) / baseline - 5) / 40, 0, 1))
    glare = float(np.mean((array.max(axis=2) > 245) & ((array.max(2) - array.min(2)) < 35)))
    edges = cv2.Canny(gray.astype(np.uint8), 60, 160)
    border = np.concatenate((edges[0], edges[-1], edges[:, 0], edges[:, -1]))
    bezel = float(np.clip(np.mean(border > 0) * 4, 0, 1))
    hsv = cv2.cvtColor(array, cv2.COLOR_RGB2HSV)
    gamut = float(np.clip(np.mean((hsv[:, :, 1] > 210) | (hsv[:, :, 2] > 245)), 0, 1))
    gray_hist = cv2.calcHist([gray.astype(np.uint8)], [0], None, [32], [0, 256])
    gray_hist /= max(float(gray_hist.sum()), 1)
    print_cue = float(np.clip(0.7 * np.mean(hsv[:, :, 1] < 30) + 0.3 * gray_hist.max(), 0, 1))
    return {"moire": moire, "glare": glare, "bezel": bezel, "gamut": gamut, "print": print_cue}


def assess_presentation_attack(
    *,
    screen_capture: bool = False,
    printed_document: bool = False,
    image: np.ndarray | None = None,
    model: Any | None = None,
) -> ModuleResult:
    """Score screen/print presentation indicators, preserving legacy flags."""
    if image is None and not screen_capture and not printed_document and model is None:
        return ModuleResult(
            "presentation",
            None,
            0.0,
            available=False,
            reasons=("presentation analysis was not run because no image or capture data was supplied",),
        )
    features = presentation_features(image) if image is not None else {}
    reasons: list[str] = []
    if screen_capture:
        reasons.append("screen presentation indicators detected")
    if printed_document:
        reasons.append("printed-document presentation indicators detected")
    if features.get("moire", 0) > 0.45:
        reasons.append("periodic moire or pixel-grid frequency detected")
    if features.get("glare", 0) > 0.08:
        reasons.append("specular glare pattern detected")
    if features.get("bezel", 0) > 0.25:
        reasons.append("screen or display-edge structure detected")
    if features.get("print", 0) > 0.7:
        reasons.append("low-saturation print/photocopy characteristics detected")
    score = min(1.0, 0.55 * int(screen_capture) + 0.55 * int(printed_document))
    if features:
        score = max(
            score,
            float(
                np.clip(
                    0.4 * features["moire"]
                    + 0.25 * features["glare"]
                    + 0.2 * features["bezel"]
                    + 0.15 * features["print"],
                    0,
                    1,
                )
            ),
        )
    if model is not None:
        prediction = _model_score(model, image)
        if prediction is not None:
            features["cnn"] = prediction
            score = max(score, prediction)
            if prediction > 0.6:
                reasons.append("presentation-attack CNN detected screen/print characteristics")
    return ModuleResult(
        "presentation",
        score,
        0.7 if features else 0.6,
        heatmap=[[score]],
        reasons=reasons,
        details={"features": features},
    )


class PresentationModule(EvidenceModule):
    """EvidenceModule adapter for image-based presentation analysis."""

    name = "presentation"

    def __init__(self, model: Any | None = None) -> None:
        self.model = model

    @timed
    def run(self, image: np.ndarray, context: Mapping[str, Any]) -> ModuleResult:
        """Analyze a capture image and optionally apply a trained CNN."""
        return assess_presentation_attack(
            image=image,
            model=context.get("presentation_model", self.model),
            screen_capture=bool(context.get("screen_capture", False)),
            printed_document=bool(context.get("printed_document", False)),
        )


def load_presentation_model(path: str | Path) -> Any:
    """Load a small Torch classifier checkpoint without importing Torch at module import."""
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("Torch is required to load a presentation model") from error
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = SmallPresentationCNN()
    model.load_state_dict(checkpoint["model"] if "model" in checkpoint else checkpoint)
    model.eval()
    return model


try:
    import torch
    from torch import Tensor, nn
except ImportError:  # pragma: no cover - optional training surface
    torch = None


if torch is not None:

    class SmallPresentationCNN(nn.Module):
        """Compact CPU-friendly classifier for screen/print captures."""

        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
            )
            self.classifier = nn.Linear(32, 1)

        def forward(self, value: Tensor) -> Tensor:
            return self.classifier(self.features(value).flatten(1))[:, 0]

else:

    class SmallPresentationCNN:  # type: ignore[no-redef]
        """Placeholder type that reports the optional Torch requirement."""

        def __init__(self) -> None:
            raise RuntimeError("Torch is required for the presentation CNN")


def _model_score(model: Any, image: np.ndarray | None) -> float | None:
    if image is None:
        return None
    try:
        import torch

        value = cv2.resize(_rgb(image), (64, 64)).astype(np.float32) / 255
        tensor = torch.from_numpy(np.transpose(value, (2, 0, 1))).unsqueeze(0)
        with torch.no_grad():
            return float(torch.sigmoid(model(tensor)).item())
    except (RuntimeError, ValueError, TypeError):
        return None


def _rgb(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError("image must have shape (height, width, 3)")
    return np.clip(array[:, :, :3], 0, 255).astype(np.uint8)
