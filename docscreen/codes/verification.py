"""QR and MRZ verification boundary."""

from docscreen.core.schemas import ModuleResult


def verify_code(*, code_present: bool, code_valid: bool | None = None) -> ModuleResult:
    """Score the presence and validity of a machine-readable document code."""
    if not code_present:
        return ModuleResult(
            "codes",
            None,
            0.0,
            available=False,
            reasons=("QR/MRZ decoding was not run because no code input was supplied",),
        )
    if code_valid is False:
        return ModuleResult(
            "codes",
            0.9,
            0.95,
            heatmap=[[0.9]],
            reasons=("machine-readable code failed validation",),
        )
    if code_valid is None:
        return ModuleResult(
            "codes",
            0.1,
            0.35,
            reasons=("machine-readable code was present but not verified",),
        )
    return ModuleResult("codes", 0.02, 0.95, reasons=("machine-readable code validated",))
