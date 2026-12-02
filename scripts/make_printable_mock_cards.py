"""Generate synthetic mock cards and A4 print sheets; no real ID data is used."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docscreen.data.synthetic_dataset import ATTACKS, apply_attack  # noqa: E402
from docscreen.data.synthetic_docs import DOC_TYPES, make_document  # noqa: E402

CARD_WIDTH_MM = 85.6
CARD_HEIGHT_MM = 53.98
A4_WIDTH_MM = 210.0
A4_HEIGHT_MM = 297.0
CARDS_PER_PAGE = 8
SHEET_COLUMNS = ("card_id", "doc_type", "label", "attack_type", "seed")


def _pixels(mm: float, dpi: int) -> int:
    return int(round(mm / 25.4 * dpi))


def _forged_indexes(per_type: int, fraction: float, rng: np.random.Generator) -> set[int]:
    count = min(per_type, int(math.floor(per_type * fraction + 0.5)))
    if count == 0:
        return set()
    return {int(index) for index in rng.choice(per_type, count, replace=False)}


def generate_print_sheets(
    per_type: int,
    output_dir: str | Path,
    capture_sheet: str | Path,
    *,
    seed: int = 42,
    forged_fraction: float = 0.5,
    dpi: int = 300,
) -> list[dict[str, str]]:
    """Create card images, A4 PNG sheets, and the card/attack seed CSV."""
    if per_type < 1:
        raise ValueError("per_type must be positive")
    if not 0 <= forged_fraction <= 1:
        raise ValueError("forged_fraction must be between 0 and 1")
    if dpi < 36:
        raise ValueError("dpi must be at least 36")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    sheet_path = Path(capture_sheet)
    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    sheet_rng = np.random.default_rng(seed)
    rows: list[dict[str, str]] = []
    cards: list[tuple[str, Image.Image, str]] = []
    card_number = 1

    for doc_type in DOC_TYPES:
        forged_indexes = _forged_indexes(per_type, forged_fraction, sheet_rng)
        for index in range(per_type):
            card_id = f"{card_number:04d}"
            card_seed = seed + card_number
            card_number += 1
            document = make_document(card_seed, doc_type)
            versions: list[tuple[str, str, np.ndarray]] = [("genuine", "none", document.image)]
            if index in forged_indexes:
                attack_rng = np.random.default_rng(card_seed * 31 + 1)
                attack_type = ATTACKS[int(sheet_rng.integers(len(ATTACKS)))]
                forged, _ = apply_attack(document, attack_type, attack_rng, card_seed)
                versions.append(("forged", attack_type, forged))

            for label, attack_type, array in versions:
                card_name = f"{doc_type}_{card_id}_{label}.png"
                card_image = Image.fromarray(array).convert("RGB")
                card_image.save(output / card_name)
                rows.append(
                    {
                        "card_id": card_id,
                        "doc_type": doc_type,
                        "label": label,
                        "attack_type": attack_type,
                        "seed": str(card_seed),
                    }
                )
                cards.append(
                    (
                        f"{card_id}  {doc_type}  {label}  attack={attack_type}",
                        card_image,
                        card_name,
                    )
                )

    with sheet_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SHEET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    page_width = _pixels(A4_WIDTH_MM, dpi)
    page_height = _pixels(A4_HEIGHT_MM, dpi)
    card_width = _pixels(CARD_WIDTH_MM, dpi)
    card_height = _pixels(CARD_HEIGHT_MM, dpi)
    label_height = max(18, int(dpi * 0.07))
    row_gap = max(12, int(dpi * 0.08))
    column_gap = (page_width - 2 * card_width) // 3
    row_pitch = card_height + label_height + row_gap
    top = (page_height - 4 * row_pitch + row_gap) // 2
    font = ImageFont.load_default(size=max(10, int(dpi * 0.045)))

    for page_index in range(math.ceil(len(cards) / CARDS_PER_PAGE)):
        page = Image.new("RGB", (page_width, page_height), "white")
        draw = ImageDraw.Draw(page)
        page_cards = cards[page_index * CARDS_PER_PAGE : (page_index + 1) * CARDS_PER_PAGE]
        for slot, (label, card_image, _) in enumerate(page_cards):
            row, column = divmod(slot, 2)
            x = column_gap + column * (card_width + column_gap)
            y = top + row * row_pitch
            resized = card_image.resize((card_width, card_height), Image.Resampling.LANCZOS)
            page.paste(resized, (x, y))
            draw.text((x, y + card_height + 3), label, fill="black", font=font)
        page.save(output / f"mock_cards_{page_index + 1:03d}.png", dpi=(dpi, dpi))

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-type", type=int, default=10, help="number of base cards per type")
    parser.add_argument("--output-dir", type=Path, default=Path("data/printable_mock_cards"))
    parser.add_argument("--capture-sheet", type=Path, default=Path("data/real/capture_sheet.csv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--forged-fraction", type=float, default=0.5)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    rows = generate_print_sheets(
        args.per_type,
        args.output_dir,
        args.capture_sheet,
        seed=args.seed,
        forged_fraction=args.forged_fraction,
        dpi=args.dpi,
    )
    forged_count = sum(row["label"] == "forged" for row in rows)
    print(
        f"Generated {len(rows) - forged_count} genuine and {forged_count} forged mock cards "
        f"across {math.ceil(len(rows) / CARDS_PER_PAGE)} A4 sheet(s)."
    )
    print(f"Print at 100% scale; card size is {CARD_WIDTH_MM} x {CARD_HEIGHT_MM} mm.")
    print(f"Capture metadata sheet: {args.capture_sheet}")


if __name__ == "__main__":
    main()
