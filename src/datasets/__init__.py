"""Dataset adapters for source-specific metadata and signal harmonization."""

from src.datasets.dreamt import DREAMTAdapter
from src.datasets.harmonized import HarmonizedEpochCollection
from src.datasets.mesa import MESAAdapter
from src.datasets.shhs import SHHSAdapter

__all__ = [
    "DREAMTAdapter",
    "HarmonizedEpochCollection",
    "MESAAdapter",
    "SHHSAdapter",
]
