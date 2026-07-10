"""MESA Sleep adapter."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.constants import MESA
from src.datasets.source_adapter import BaseEpochAdapter


MESA_SIGNAL_ALIASES = {
    "ecg": "ibi",
    "rr": "ibi",
    "rrinterval": "ibi",
    "ibi": "ibi",
    "heart_rate": "hr",
    "heartrate": "hr",
    "hr": "hr",
    "pleth": "bvp",
    "pulse": "bvp",
    "pulsewave": "bvp",
}


@dataclass
class MESAAdapter(BaseEpochAdapter):
    """Adapter for MESA PSG-derived epoch metadata."""

    dataset_id: str = MESA
    signal_aliases: dict[str, str] = field(default_factory=lambda: dict(MESA_SIGNAL_ALIASES))
