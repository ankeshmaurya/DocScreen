import json

import numpy as np

from docscreen.core.schemas import ModuleResult
from docscreen.data.manifest import ManifestRecord, read_manifest, write_manifest
from scripts.cache_module_outputs import (
    MODULE_NAMES,
    _compact_result,
    _rename_result,
    cache_manifest,
    cache_results,
)


def test_cache_persists_aligned_records_and_compact_module_results(tmp_path) -> None:
    record = ManifestRecord(
        str(tmp_path / "mock.png"),
        "pan",
        "forged",
        "text_replace",
        "synthetic",
        group_id="mock-card",
    )
    original = ModuleResult(
        "quality",
        0.4,
        0.8,
        heatmap=np.ones((4, 4)),
        details={"quality_result": {"blur": 0.4}, "large": "discard"},
    )
    compact = _compact_result(original)
    renamed = _rename_result(ModuleResult("forensics", 0.7, 0.8), "patch_forensics")
    output = cache_results([[compact, renamed]], [1], tmp_path / "cache.json", [record])
    payload = json.loads(output.read_text(encoding="utf-8"))

    assert payload["records"][0]["group_id"] == "mock-card"
    assert payload["rows"][0][0]["heatmap"] is None
    assert payload["rows"][0][0]["details"] == {"quality_result": {"blur": 0.4}}
    assert payload["rows"][0][1]["name"] == "patch_forensics"


def test_cache_manifest_computes_all_active_module_outputs_locally(tmp_path) -> None:
    image_path = tmp_path / "synthetic.npy"
    np.save(image_path, np.full((32, 48, 3), 127, dtype=np.uint8))
    record = ManifestRecord(
        str(image_path),
        "pan",
        "genuine",
        "none",
        "synthetic",
        group_id="synthetic-card",
        seed="701",
    )
    manifest = tmp_path / "manifest.csv"
    write_manifest([record], manifest)

    cache_path = cache_manifest(manifest, tmp_path / "computed-cache.json")
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    cached_names = {item["name"] for item in payload["rows"][0]}

    assert cached_names == set(MODULE_NAMES)
    assert read_manifest(manifest)[0].group_id == "synthetic-card"


def test_cache_requires_confirmation_for_real_rows(tmp_path) -> None:
    record = ManifestRecord(
        str(tmp_path / "missing.png"),
        "pan",
        "genuine",
        "none",
        "real",
        group_id="printed-card",
    )
    manifest = tmp_path / "real.csv"
    write_manifest([record], manifest)

    try:
        cache_manifest(manifest, tmp_path / "cache.json")
    except ValueError as error:
        assert "--confirm-mock-captures" in str(error)
    else:
        raise AssertionError("real data cache should require mock-capture confirmation")
