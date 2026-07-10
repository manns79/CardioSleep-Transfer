"""Feature extraction helpers for epoch-level cardiovascular summaries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from statistics import fmean, median, pstdev

from src.constants import DREAMT_CV_SIGNALS


def basic_signal_features(values: Sequence[float], prefix: str) -> dict[str, float]:
    """Compute compact summary features for one epoch signal."""

    if not values:
        return {
            f"{prefix}_count": 0.0,
            f"{prefix}_mean": 0.0,
            f"{prefix}_std": 0.0,
            f"{prefix}_min": 0.0,
            f"{prefix}_median": 0.0,
            f"{prefix}_max": 0.0,
        }
    numeric = [float(value) for value in values]
    return {
        f"{prefix}_count": float(len(numeric)),
        f"{prefix}_mean": float(fmean(numeric)),
        f"{prefix}_std": float(pstdev(numeric)) if len(numeric) > 1 else 0.0,
        f"{prefix}_min": float(min(numeric)),
        f"{prefix}_median": float(median(numeric)),
        f"{prefix}_max": float(max(numeric)),
    }


def extract_cardiovascular_features(signals: Mapping[str, Sequence[float]]) -> dict[str, float]:
    """Extract features for the target DREAMT cardiovascular signal family."""

    features: dict[str, float] = {}
    for signal_name in DREAMT_CV_SIGNALS:
        if signal_name in signals:
            features.update(basic_signal_features(signals[signal_name], signal_name))
    return features
