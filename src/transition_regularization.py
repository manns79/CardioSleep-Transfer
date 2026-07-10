"""Transition priors and regularization utilities."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import log

from src.constants import NREM, REM, SLEEP_LABELS, WAKE, map_sleep_stage_to_three_class


DEFAULT_TRANSITION_PRIOR: dict[str, dict[str, float]] = {
    WAKE: {WAKE: 0.80, NREM: 0.18, REM: 0.02},
    NREM: {WAKE: 0.06, NREM: 0.88, REM: 0.06},
    REM: {WAKE: 0.10, NREM: 0.05, REM: 0.85},
}


def transition_count_matrix(labels: Sequence[object], normalize: bool = False) -> dict[str, dict[str, float]]:
    """Count label-to-label transitions in a sequence."""

    mapped = [map_sleep_stage_to_three_class(label) for label in labels]
    matrix = {label: {other: 0.0 for other in SLEEP_LABELS} for label in SLEEP_LABELS}
    for previous, current in zip(mapped, mapped[1:]):
        matrix[previous][current] += 1.0

    if normalize:
        for previous in SLEEP_LABELS:
            total = sum(matrix[previous].values())
            if total:
                matrix[previous] = {
                    current: value / total for current, value in matrix[previous].items()
                }
    return matrix


def transition_negative_log_prior(
    labels: Sequence[object],
    prior: Mapping[str, Mapping[str, float]] | None = None,
    epsilon: float = 1e-8,
) -> float:
    """Score a predicted sequence against a transition prior."""

    mapped = [map_sleep_stage_to_three_class(label) for label in labels]
    if len(mapped) < 2:
        return 0.0
    transition_prior = prior or DEFAULT_TRANSITION_PRIOR
    penalties = [
        -log(max(float(transition_prior[previous][current]), epsilon))
        for previous, current in zip(mapped, mapped[1:])
    ]
    return sum(penalties) / len(penalties)


def transition_regularization_loss(labels: Sequence[object], weight: float = 1.0) -> float:
    """Weighted transition prior penalty for hard-label diagnostics."""

    if weight < 0:
        raise ValueError("weight must be non-negative")
    return weight * transition_negative_log_prior(labels)
