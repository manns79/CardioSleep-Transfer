"""Utilities for working with harmonized multi-source epoch collections."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping

from src.constants import DREAMT, TEST
from src.schemas import HarmonizedEpoch, validate_harmonized_epochs


def _record_value(record: Mapping[str, object], key: str) -> object:
    if key not in record:
        raise KeyError(f"Missing required key {key!r}")
    return record[key]


@dataclass
class HarmonizedEpochCollection:
    """Small container with validation helpers for harmonized epochs."""

    epochs: list[HarmonizedEpoch]

    def __post_init__(self) -> None:
        validate_harmonized_epochs(self.epochs)

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, object]]) -> "HarmonizedEpochCollection":
        return cls([HarmonizedEpoch.from_record(record) for record in records])

    def by_dataset(self) -> dict[str, list[HarmonizedEpoch]]:
        grouped: dict[str, list[HarmonizedEpoch]] = defaultdict(list)
        for epoch in self.epochs:
            grouped[epoch.dataset_id].append(epoch)
        return dict(grouped)

    def participant_ids(self, dataset_id: str | None = None) -> set[str]:
        return {
            epoch.participant_id
            for epoch in self.epochs
            if dataset_id is None or epoch.dataset_id == dataset_id
        }

    def split_counts(self) -> Counter[tuple[str, str]]:
        return Counter((epoch.dataset_id, epoch.split) for epoch in self.epochs)


def assert_participant_level_split(records: Iterable[Mapping[str, object]]) -> None:
    """Ensure each dataset participant appears in only one split."""

    seen: dict[tuple[str, str], str] = {}
    for record in records:
        key = (str(_record_value(record, "dataset_id")), str(_record_value(record, "participant_id")))
        split = str(_record_value(record, "split"))
        prior = seen.get(key)
        if prior is not None and prior != split:
            raise ValueError(f"Participant {key!r} appears in both {prior!r} and {split!r}")
        seen[key] = split


def assert_final_test_is_dreamt(epochs: Iterable[HarmonizedEpoch]) -> None:
    """Validate that the final test split contains only held-out DREAMT epochs."""

    offenders = sorted({epoch.dataset_id for epoch in epochs if epoch.split == TEST and epoch.dataset_id != DREAMT})
    if offenders:
        raise ValueError(f"Final test split must be DREAMT-only; found {offenders!r}")
