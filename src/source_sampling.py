"""Source-balanced sampling helpers for mixed DREAMT/MESA/SHHS training."""

from __future__ import annotations

from collections import Counter, defaultdict
from random import Random
from typing import Mapping, Sequence


def _source_value(record: object, source_key: str) -> str:
    if isinstance(record, Mapping):
        return str(record[source_key])
    return str(getattr(record, source_key))


def compute_source_weights(records: Sequence[object], source_key: str = "dataset_id") -> list[float]:
    """Return inverse-frequency weights so each source contributes equally in expectation."""

    if not records:
        return []
    counts = Counter(_source_value(record, source_key) for record in records)
    return [1.0 / counts[_source_value(record, source_key)] for record in records]


def source_balanced_indices(
    records: Sequence[object],
    source_key: str = "dataset_id",
    samples_per_source: int | None = None,
    replacement: bool = True,
    seed: int = 13,
) -> list[int]:
    """Return indices arranged so each source has the same number of samples."""

    grouped: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        grouped[_source_value(record, source_key)].append(index)

    if not grouped:
        return []

    rng = Random(seed)
    if samples_per_source is None:
        samples_per_source = max(len(indices) for indices in grouped.values()) if replacement else min(
            len(indices) for indices in grouped.values()
        )

    balanced: list[int] = []
    for source in sorted(grouped):
        indices = list(grouped[source])
        if not indices:
            continue
        rng.shuffle(indices)
        if replacement:
            selected = [indices[i % len(indices)] for i in range(samples_per_source)]
        else:
            selected = indices[:samples_per_source]
        balanced.extend(selected)

    rng.shuffle(balanced)
    return balanced
