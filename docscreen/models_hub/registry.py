"""Metadata for optional pretrained models used by docscreen."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    """Download and provenance metadata for one model."""

    source: str
    version: str
    license: str
    local_path: str
    sha256: str | None
    task: str
    cpu_ok: bool

    def __getitem__(self, key: str) -> object:
        """Allow dictionary-style access for config and notebook users."""
        return getattr(self, key)

    @property
    def path(self) -> Path:
        """Return the default path under the repository weights directory."""
        return Path("weights") / self.local_path


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "paddleocr": ModelSpec(
        "https://github.com/PaddlePaddle/PaddleOCR",
        "3.x / PP-OCRv5",
        "Apache-2.0",
        "paddleocr/paddleocr-model.tar",
        None,
        "OCR and field extraction",
        True,
    ),
    "pp_doclayoutv3": ModelSpec(
        "https://huggingface.co/PaddlePaddle/PP-DocLayoutV3",
        "1.0",
        "Apache-2.0",
        "pp_doclayoutv3/model.pdmodel",
        None,
        "document layout detection",
        True,
    ),
    "trufor": ModelSpec(
        "https://github.com/grip-unina/TruFor",
        "official-repository",
        "Non-commercial and nonprofit research only; official TruFor license",
        "trufor/trufor.pth",
        None,
        "image manipulation localization",
        True,
    ),
    "ngiml": ModelSpec(
        "https://huggingface.co/juhenes/ngiml",
        "CASIA2-EffNet-42.pt",
        "Apache-2.0 model card; verify inference-repository terms",
        "ngiml/CASIA2-EffNet-42.pt",
        None,
        "image manipulation detection",
        True,
    ),
    "insightface_buffalo_l": ModelSpec(
        "https://github.com/deepinsight/insightface",
        "0.7.3",
        "Non-commercial research only; verify InsightFace model terms",
        "insightface/models/buffalo_l",
        None,
        "face detection and recognition",
        True,
    ),
}
