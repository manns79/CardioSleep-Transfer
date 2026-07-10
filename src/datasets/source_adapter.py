"""Base adapter for converting source epoch metadata into harmonized epochs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from src.constants import CARDIOVASCULAR_COMPATIBLE_SIGNALS, normalize_token
from src.schemas import HarmonizedEpoch


def _get_first(record: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in record and record[key] is not None:
            return record[key]
    return default


@dataclass
class BaseEpochAdapter:
    """Normalize source-specific fields into the shared epoch schema."""

    dataset_id: str
    signal_aliases: dict[str, str] = field(default_factory=dict)

    def canonical_signal(self, signal: object) -> str:
        token = normalize_token(signal)
        return self.signal_aliases.get(token, token)

    def canonical_signals(self, signals: object) -> tuple[str, ...]:
        if signals is None:
            return ()
        if isinstance(signals, str):
            values = [part.strip() for part in signals.split(",")]
        else:
            values = list(signals)

        seen: set[str] = set()
        canonical: list[str] = []
        for value in values:
            signal = self.canonical_signal(value)
            if signal and signal not in seen:
                canonical.append(signal)
                seen.add(signal)
        return tuple(canonical)

    def cardiovascular_signals(self, signals: object) -> tuple[str, ...]:
        canonical = self.canonical_signals(signals)
        return tuple(signal for signal in canonical if signal in CARDIOVASCULAR_COMPATIBLE_SIGNALS)

    def adapt_epoch(self, record: Mapping[str, Any], split: str | None = None) -> HarmonizedEpoch:
        raw_label = _get_first(record, "raw_label", "stage", "sleep_stage", "label", "mapped_label")
        signals = _get_first(record, "available_signals", "signals", "channel_names", default=())
        source_metadata = dict(record.get("source_metadata", {}))
        source_metadata.update(
            {
                "raw_label": raw_label,
                "source_dataset": self.dataset_id,
                "signal_aliases": dict(self.signal_aliases),
            }
        )

        return HarmonizedEpoch(
            dataset_id=self.dataset_id,
            participant_id=_get_first(record, "participant_id", "subject_id", "nsrrid"),
            recording_id=_get_first(record, "recording_id", "night_id", "visit_id", default="main"),
            epoch_id=_get_first(record, "epoch_id", "epoch", "epoch_number"),
            start_time=record["start_time"],
            end_time=record["end_time"],
            mapped_label=raw_label,
            split=split if split is not None else record["split"],
            available_signals=self.canonical_signals(signals),
            source_metadata=source_metadata,
        )
