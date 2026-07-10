"""Signal quality summaries used during adapter validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite


def finite_fraction(values: Sequence[float | None]) -> float:
    """Fraction of samples that are present and finite."""

    if not values:
        return 0.0
    finite = sum(value is not None and isfinite(float(value)) for value in values)
    return finite / len(values)


def missing_fraction(values: Sequence[float | None]) -> float:
    """Fraction of samples that are missing or non-finite."""

    return 1.0 - finite_fraction(values)


def signal_quality_summary(signals: Mapping[str, Sequence[float | None]]) -> dict[str, dict[str, float]]:
    """Compute simple quality summaries for each signal channel."""

    return {
        name: {
            "n_samples": float(len(values)),
            "finite_fraction": finite_fraction(values),
            "missing_fraction": missing_fraction(values),
        }
        for name, values in signals.items()
    }
