"""Image preprocessing interfaces."""

from docscreen.preprocessing.image import normalize_image
from docscreen.preprocessing.pipeline import (
    PreprocessedImage,
    illumination_normalize,
    load_image,
    perspective_correct,
    preprocess,
)

__all__ = [
    "PreprocessedImage",
    "illumination_normalize",
    "load_image",
    "normalize_image",
    "perspective_correct",
    "preprocess",
]
