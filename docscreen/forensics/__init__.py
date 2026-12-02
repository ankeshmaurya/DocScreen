"""Image manipulation forensics."""

from docscreen.forensics.analysis import analyze_forensics
from docscreen.forensics.classical import ClassicalForensicsModule, analyze_classical

__all__ = [
    "ClassicalForensicsModule",
    "DeepForensicsModule",
    "NGIMLModule",
    "TruForModule",
    "TamperUNet",
    "analyze_classical",
    "analyze_forensics",
]


def __getattr__(name: str) -> object:
    """Load optional deep-learning components only when requested."""
    if name in {"DeepForensicsModule", "TamperUNet"}:
        from docscreen.forensics.deep import DeepForensicsModule, TamperUNet

        return {"DeepForensicsModule": DeepForensicsModule, "TamperUNet": TamperUNet}[name]
    if name == "TruForModule":
        from docscreen.forensics.trufor_module import TruForModule

        return TruForModule
    if name == "NGIMLModule":
        from docscreen.forensics.ngiml_module import NGIMLModule

        return NGIMLModule
    raise AttributeError(name)
