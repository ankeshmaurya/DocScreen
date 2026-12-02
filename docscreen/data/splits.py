"""Leakage-safe dataset split protocols."""

from collections import defaultdict
from pathlib import Path
from random import Random

from docscreen.data.manifest import ManifestRecord, write_manifest


def _group(record: ManifestRecord) -> str:
    return record.group_id or Path(record.path).stem.split("__", 1)[0].split("_", 1)[0]


def _write(
    records: list[ManifestRecord], output: str | Path, train: set[str], test: set[str]
) -> None:
    overlap = train & test
    if overlap:
        raise ValueError(f"group leakage: groups assigned to train and test: {sorted(overlap)}")
    all_groups = {_group(record) for record in records}
    if train | test != all_groups:
        raise ValueError("split does not assign every group to exactly one side")
    result = [
        ManifestRecord(
            r.path,
            r.doc_type,
            r.label,
            r.attack_type,
            r.source,
            r.mask_path,
            "train" if _group(r) in train else "test",
            _group(r),
            r.device,
            r.condition,
            r.lighting,
            r.distance,
            r.location,
            r.fraud_pattern,
            r.seed,
        )
        for r in records
    ]
    assert_no_group_leakage(result)
    write_manifest(result, output)


def assert_no_group_leakage(records: list[ManifestRecord]) -> None:
    """Raise when a group appears in more than one non-empty split."""
    split_by_group: dict[str, set[str]] = defaultdict(set)
    for record in records:
        if record.split:
            split_by_group[_group(record)].add(record.split)
    leaked = sorted(group for group, splits in split_by_group.items() if len(splits) > 1)
    if leaked:
        raise ValueError(f"group leakage across splits: {leaked}")


def random_stratified(
    records: list[ManifestRecord], output: str | Path, test_size: float = 0.2, seed: int = 42
) -> None:
    """Split by groups while approximately preserving label/doc-type strata."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    rng = Random(seed)
    strata: dict[tuple[tuple[str, str], ...], list[str]] = defaultdict(list)
    members: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for record in records:
        members[_group(record)].add((record.doc_type, record.label))
    for group_id, labels in members.items():
        strata[tuple(sorted(labels))].append(group_id)
    train: set[str] = set()
    test: set[str] = set()
    for group_ids in strata.values():
        rng.shuffle(group_ids)
        if len(group_ids) == 1:
            cutoff = int(rng.random() < test_size)
        else:
            cutoff = min(len(group_ids) - 1, max(1, round(len(group_ids) * test_size)))
        test.update(group_ids[:cutoff])
        train.update(group_ids[cutoff:])
    all_groups = set(members)
    if len(all_groups) > 1 and not test:
        group_id = rng.choice(sorted(train))
        train.remove(group_id)
        test.add(group_id)
    if len(all_groups) > 1 and not train:
        group_id = rng.choice(sorted(test))
        test.remove(group_id)
        train.add(group_id)
    _write(records, output, train, test)


def leave_document_type_out(
    records: list[ManifestRecord], output: str | Path, held_out: str
) -> None:
    """Train on all document types except the held-out type."""
    if not any(record.doc_type == held_out for record in records):
        raise ValueError(f"held-out document type is absent: {held_out}")
    held_groups = {_group(r) for r in records if r.doc_type == held_out}
    _write(
        records,
        output,
        {_group(r) for r in records} - held_groups,
        held_groups,
    )


def leave_attack_out(records: list[ManifestRecord], output: str | Path, held_out: str) -> None:
    """Train on known attacks and test exclusively on one unseen attack."""
    if not any(record.attack_type == held_out for record in records):
        raise ValueError(f"held-out attack is absent: {held_out}")
    held_groups = {_group(r) for r in records if r.attack_type == held_out}
    _write(
        records,
        output,
        {_group(r) for r in records} - held_groups,
        held_groups,
    )


def leave_location_out(records: list[ManifestRecord], output: str | Path, held_out: str) -> None:
    """Test on one acquisition location without splitting shared document groups."""
    if not any(record.location == held_out for record in records):
        raise ValueError(f"held-out location is absent: {held_out}")
    held_groups = {_group(r) for r in records if r.location == held_out}
    _write(
        records,
        output,
        {_group(r) for r in records} - held_groups,
        held_groups,
    )


def synthetic_train_real_test(records: list[ManifestRecord], output: str | Path) -> None:
    """Train on synthetic documents and test on real documents."""
    held_groups = {_group(r) for r in records if r.source == "real"}
    _write(
        records,
        output,
        {_group(r) for r in records} - held_groups,
        held_groups,
    )
