"""Dataset statistics reporting."""

import json
from collections import Counter
from pathlib import Path

from docscreen.data.manifest import read_manifest


def write_statistics(manifest: str | Path, output: str | Path) -> dict[str, dict[str, int]]:
    """Write counts by document type, attack type, and source."""
    records = read_manifest(manifest)
    report = {
        "doc_type": dict(Counter(record.doc_type for record in records)),
        "attack_type": dict(Counter(record.attack_type for record in records)),
        "source": dict(Counter(record.source for record in records)),
        "label": dict(Counter(record.label for record in records)),
        "total": {"count": len(records)},
    }
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
