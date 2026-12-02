"""Face consistency and photo-tamper checks."""

from docscreen.face.consistency import (
    FaceModule,
    assess_face_consistency,
    detect_photo,
    photo_tamper_cues,
)

__all__ = ["FaceModule", "assess_face_consistency", "detect_photo", "photo_tamper_cues"]
