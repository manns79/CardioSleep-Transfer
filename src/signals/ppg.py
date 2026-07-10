"""PPG/BVP helpers for wearable-compatible pulse representations."""

from __future__ import annotations

from collections.abc import Sequence
from statistics import fmean, pstdev


def standardize_bvp(samples: Sequence[float]) -> list[float]:
    """Return z-scored BVP samples, using a unit scale for constant signals."""

    if not samples:
        return []
    mean = fmean(samples)
    scale = pstdev(samples) or 1.0
    return [float((value - mean) / scale) for value in samples]
