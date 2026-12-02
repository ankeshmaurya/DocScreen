"""Rank short, human-readable reasons from evidence results."""

from __future__ import annotations

from collections.abc import Iterable

from docscreen.core.schemas import ModuleResult


def ranked_reasons(
    results: Iterable[ModuleResult],
    *,
    limit: int = 5,
) -> list[str]:
    """Return unique reasons ranked by module severity and evidence score."""
    candidates: list[tuple[float, str]] = []
    for result in results:
        if not result.available or result.score is None:
            continue
        severity = _severity(result.score)
        for reason in result.reasons:
            contribution = result.details.get("fusion_contribution")
            suffix = (
                f" (fusion contribution {float(contribution):+.3f})"
                if isinstance(contribution, (int, float))
                else ""
            )
            candidates.append(
                (result.score, f"[{severity}] {result.name}: {_plain(reason)}{suffix}")
            )
    candidates.sort(key=lambda item: item[0], reverse=True)
    unique: list[str] = []
    for _, reason in candidates:
        if reason not in unique:
            unique.append(reason)
        if len(unique) >= limit:
            break
    return unique


def _severity(score: float) -> str:
    return "HIGH" if score >= 0.8 else "MEDIUM" if score >= 0.5 else "LOW"


def _plain(reason: str) -> str:
    replacements = {
        "document number check digit failed": "Document number fails the checksum",
        "photo colour statistics differ from the surrounding document": (
            "Photo region has different colour statistics than the rest of the card"
        ),
        "photo sharpness differs from the surrounding document": (
            "Photo region has different sharpness than the rest of the card"
        ),
        "photo noise statistics differ from the surrounding document": (
            "Photo region has a different noise pattern than the rest of the card"
        ),
    }
    return replacements.get(reason, reason[:1].upper() + reason[1:])
