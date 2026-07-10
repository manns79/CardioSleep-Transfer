"""DREAMT Empatica E4 adapter."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.constants import DREAMT
from src.datasets.source_adapter import BaseEpochAdapter


DREAMT_SIGNAL_ALIASES = {
    "bvp": "bvp",
    "bloodvolumepulse": "bvp",
    "ibi": "ibi",
    "interbeatinterval": "ibi",
    "hr": "hr",
    "heartrate": "hr",
    "acc": "movement",
    "accelerometer": "movement",
    "activity": "movement",
}


@dataclass
class DREAMTAdapter(BaseEpochAdapter):
    """Adapter for DREAMT manifests and epoch metadata."""

    dataset_id: str = DREAMT
    signal_aliases: dict[str, str] = field(default_factory=lambda: dict(DREAMT_SIGNAL_ALIASES))
