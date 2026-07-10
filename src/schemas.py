"""Harmonized epoch schemas shared by adapters, training, and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping

from src.constants import EPOCH_SECONDS, SLEEP_LABELS, map_sleep_stage_to_three_class
from src.constants import normalize_dataset_id, normalize_split


def _parse_time(value: object) -> datetime:
    if isinstance(value, datetime):
        return value
    if hasattr(value, "to_pydatetime"):
        return value.to_pydatetime()
    if isinstance(value, str):
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    raise TypeError(f"Expected datetime-like value, got {type(value).__name__}")


def _coerce_signals(values: object) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, str):
        values = [part.strip() for part in values.split(",")]
    seen: set[str] = set()
    signals: list[str] = []
    for value in values:  # type: ignore[union-attr]
        signal = str(value).strip().lower()
        if signal and signal not in seen:
            signals.append(signal)
            seen.add(signal)
    return tuple(signals)


@dataclass
class HarmonizedEpoch:
    """One 30-second labeled epoch after cross-dataset harmonization."""

    dataset_id: str
    participant_id: str
    recording_id: str
    epoch_id: str | int
    start_time: datetime | str
    end_time: datetime | str
    mapped_label: str
    split: str
    available_signals: tuple[str, ...] | list[str] | str = field(default_factory=tuple)
    source_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.dataset_id = normalize_dataset_id(self.dataset_id)
        self.participant_id = str(self.participant_id)
        self.recording_id = str(self.recording_id)
        self.start_time = _parse_time(self.start_time)
        self.end_time = _parse_time(self.end_time)
        self.mapped_label = map_sleep_stage_to_three_class(self.mapped_label)
        self.split = normalize_split(self.split)
        self.available_signals = _coerce_signals(self.available_signals)
        self.source_metadata = dict(self.source_metadata)

        if self.end_time <= self.start_time:
            raise ValueError("end_time must be after start_time")
        duration = self.duration_seconds
        if abs(duration - EPOCH_SECONDS) > 1e-6:
            raise ValueError(f"Expected {EPOCH_SECONDS}s epoch, got {duration:g}s")

    @property
    def duration_seconds(self) -> float:
        return (self.end_time - self.start_time).total_seconds()

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (
            self.dataset_id,
            self.participant_id,
            self.recording_id,
            str(self.epoch_id),
        )

    def to_record(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "participant_id": self.participant_id,
            "recording_id": self.recording_id,
            "epoch_id": self.epoch_id,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat(),
            "mapped_label": self.mapped_label,
            "split": self.split,
            "available_signals": list(self.available_signals),
            "source_metadata": dict(self.source_metadata),
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "HarmonizedEpoch":
        return cls(
            dataset_id=record["dataset_id"],
            participant_id=record["participant_id"],
            recording_id=record["recording_id"],
            epoch_id=record["epoch_id"],
            start_time=record["start_time"],
            end_time=record["end_time"],
            mapped_label=record["mapped_label"],
            split=record["split"],
            available_signals=record.get("available_signals", ()),
            source_metadata=record.get("source_metadata", {}),
        )


def validate_harmonized_epochs(epochs: list[HarmonizedEpoch]) -> None:
    """Validate collection-level invariants for harmonized epochs."""

    keys = [epoch.key for epoch in epochs]
    duplicates = {key for key in keys if keys.count(key) > 1}
    if duplicates:
        raise ValueError(f"Duplicate harmonized epoch keys: {sorted(duplicates)!r}")

    labels = {epoch.mapped_label for epoch in epochs}
    unsupported = labels.difference(SLEEP_LABELS)
    if unsupported:
        raise ValueError(f"Unsupported mapped labels: {sorted(unsupported)!r}")
