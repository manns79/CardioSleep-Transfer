"""Simple resampling helpers for regularly sampled signals."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence


def regular_time_grid(start: float, stop: float, sampling_rate_hz: float) -> list[float]:
    """Create a regular time grid over [start, stop) at the requested sampling rate."""

    if sampling_rate_hz <= 0:
        raise ValueError("sampling_rate_hz must be positive")
    if stop <= start:
        raise ValueError("stop must be after start")
    step = 1.0 / sampling_rate_hz
    count = int((stop - start) * sampling_rate_hz)
    return [start + i * step for i in range(count)]


def resample_linear(
    times: Sequence[float],
    values: Sequence[float],
    target_times: Sequence[float],
) -> list[float]:
    """Linearly interpolate values at target times."""

    if len(times) != len(values):
        raise ValueError("times and values must have the same length")
    if not times:
        return []
    if any(next_time <= time for time, next_time in zip(times, times[1:])):
        raise ValueError("times must be strictly increasing")

    output: list[float] = []
    for target in target_times:
        if target <= times[0]:
            output.append(float(values[0]))
            continue
        if target >= times[-1]:
            output.append(float(values[-1]))
            continue
        right = bisect_right(times, target)
        left = right - 1
        span = times[right] - times[left]
        fraction = (target - times[left]) / span
        interpolated = values[left] + fraction * (values[right] - values[left])
        output.append(float(interpolated))
    return output
