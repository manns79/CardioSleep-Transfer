"""Transition-boundary error analysis helpers."""

from __future__ import annotations

from collections.abc import Sequence

from src.constants import map_sleep_stage_to_three_class
from src.evaluate import macro_f1


def transition_boundary_mask(labels: Sequence[object], radius: int = 1) -> list[bool]:
    """Mark epochs within a radius of any true sleep-stage transition."""

    if radius < 0:
        raise ValueError("radius must be non-negative")
    mapped = [map_sleep_stage_to_three_class(label) for label in labels]
    mask = [False] * len(mapped)
    for index in range(1, len(mapped)):
        if mapped[index] != mapped[index - 1]:
            start = max(0, index - 1 - radius)
            stop = min(len(mapped), index + radius + 1)
            for mask_index in range(start, stop):
                mask[mask_index] = True
    return mask


def macro_f1_near_and_away_from_transitions(
    y_true: Sequence[object],
    y_pred: Sequence[object],
    radius: int = 1,
) -> dict[str, float]:
    """Compute macro F1 near and away from true transition boundaries."""

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    mask = transition_boundary_mask(y_true, radius=radius)

    near_true = [label for label, is_near in zip(y_true, mask) if is_near]
    near_pred = [label for label, is_near in zip(y_pred, mask) if is_near]
    away_true = [label for label, is_near in zip(y_true, mask) if not is_near]
    away_pred = [label for label, is_near in zip(y_pred, mask) if not is_near]

    return {
        "near_transition_macro_f1": macro_f1(near_true, near_pred) if near_true else 0.0,
        "away_from_transition_macro_f1": macro_f1(away_true, away_pred) if away_true else 0.0,
    }
