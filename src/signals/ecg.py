"""ECG-derived RR, IBI, and heart-rate helpers."""

from __future__ import annotations

from collections.abc import Sequence


def rr_intervals_from_r_peaks(r_peak_times_seconds: Sequence[float]) -> list[float]:
    """Compute RR intervals in seconds from monotonically increasing R-peak times."""

    if any(curr <= prev for prev, curr in zip(r_peak_times_seconds, r_peak_times_seconds[1:])):
        raise ValueError("R-peak times must be strictly increasing")
    return [
        float(curr - prev)
        for prev, curr in zip(r_peak_times_seconds, r_peak_times_seconds[1:])
    ]


def ibi_ms_from_rr(rr_intervals_seconds: Sequence[float]) -> list[float]:
    """Convert RR intervals in seconds to IBI values in milliseconds."""

    if any(value <= 0 for value in rr_intervals_seconds):
        raise ValueError("RR intervals must be positive")
    return [float(value * 1000.0) for value in rr_intervals_seconds]


def heart_rate_from_rr(rr_intervals_seconds: Sequence[float]) -> list[float]:
    """Convert RR intervals in seconds to instantaneous heart rate in bpm."""

    if any(value <= 0 for value in rr_intervals_seconds):
        raise ValueError("RR intervals must be positive")
    return [float(60.0 / value) for value in rr_intervals_seconds]
