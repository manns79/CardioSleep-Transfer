"""SHHS adapter."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.constants import SHHS
from src.datasets.source_adapter import BaseEpochAdapter


SHHS_SIGNAL_ALIASES = {
    "ecg": "ibi",
    "rr": "ibi",
    "rrinterval": "ibi",
    "rr_interval": "ibi",
    "ibi": "ibi",
    "heart_rate": "hr",
    "heartrate": "hr",
    "hr": "hr",
    "pleth": "bvp",
    "ppg": "bvp",
    "pulse": "bvp",
}


@dataclass
class SHHSAdapter(BaseEpochAdapter):
    """Adapter for SHHS PSG-derived epoch metadata."""

    dataset_id: str = SHHS
    signal_aliases: dict[str, str] = field(default_factory=lambda: dict(SHHS_SIGNAL_ALIASES))
