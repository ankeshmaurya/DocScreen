"""Capture and presentation degradation simulators."""

from docscreen.data.degrade.simulators import (
    defocus_blur,
    glare,
    jpeg_recompression,
    motion_blur,
    perspective_warp,
    photocopy,
    printed_rephotographed,
    screen_capture,
)

__all__ = [
    "motion_blur",
    "defocus_blur",
    "glare",
    "perspective_warp",
    "jpeg_recompression",
    "photocopy",
    "screen_capture",
    "printed_rephotographed",
]
