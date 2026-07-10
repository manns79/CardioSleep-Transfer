"""Evaluation metrics for three-class sleep staging."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from src.constants import EPOCH_SECONDS, NREM, REM, SLEEP_LABELS, WAKE, map_sleep_stage_to_three_class
from src.transition_regularization import transition_count_matrix


def _mapped_sequence(labels: Sequence[object]) -> list[str]:
    return [map_sleep_stage_to_three_class(label) for label in labels]


def confusion_counts(
    y_true: Sequence[object],
    y_pred: Sequence[object],
    labels: Sequence[str] = SLEEP_LABELS,
) -> dict[str, dict[str, int]]:
    """Return a true-label by predicted-label confusion matrix."""

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    mapped_true = _mapped_sequence(y_true)
    mapped_pred = _mapped_sequence(y_pred)
    matrix = {label: {other: 0 for other in labels} for label in labels}
    for true_label, pred_label in zip(mapped_true, mapped_pred):
        matrix[true_label][pred_label] += 1
    return matrix


def per_class_metrics(
    y_true: Sequence[object],
    y_pred: Sequence[object],
    labels: Sequence[str] = SLEEP_LABELS,
) -> dict[str, dict[str, float]]:
    """Compute precision, recall, and F1 for each class."""

    matrix = confusion_counts(y_true, y_pred, labels)
    metrics: dict[str, dict[str, float]] = {}
    for label in labels:
        tp = matrix[label][label]
        fp = sum(matrix[other][label] for other in labels if other != label)
        fn = sum(matrix[label][other] for other in labels if other != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        metrics[label] = {"precision": precision, "recall": recall, "f1": f1}
    return metrics


def macro_f1(y_true: Sequence[object], y_pred: Sequence[object]) -> float:
    """Compute unweighted macro F1 across Wake, Non-REM, and REM."""

    metrics = per_class_metrics(y_true, y_pred)
    return sum(class_metrics["f1"] for class_metrics in metrics.values()) / len(metrics)


def participant_macro_f1(
    y_true: Sequence[object],
    y_pred: Sequence[object],
    participant_ids: Sequence[object],
) -> dict[str, float]:
    """Compute macro F1 separately for each participant."""

    if not (len(y_true) == len(y_pred) == len(participant_ids)):
        raise ValueError("y_true, y_pred, and participant_ids must have the same length")
    grouped_true: dict[str, list[object]] = defaultdict(list)
    grouped_pred: dict[str, list[object]] = defaultdict(list)
    for true_label, pred_label, participant_id in zip(y_true, y_pred, participant_ids):
        key = str(participant_id)
        grouped_true[key].append(true_label)
        grouped_pred[key].append(pred_label)
    return {
        participant_id: macro_f1(grouped_true[participant_id], grouped_pred[participant_id])
        for participant_id in sorted(grouped_true)
    }


def predicted_vs_true_transition_matrices(
    y_true: Sequence[object],
    y_pred: Sequence[object],
) -> dict[str, dict[str, dict[str, float]]]:
    """Return normalized transition matrices for true and predicted label sequences."""

    return {
        "true": transition_count_matrix(y_true, normalize=True),
        "predicted": transition_count_matrix(y_pred, normalize=True),
    }


def duration_errors(
    y_true: Sequence[object],
    y_pred: Sequence[object],
    epoch_seconds: int = EPOCH_SECONDS,
) -> dict[str, float]:
    """Compute REM duration and total sleep time errors in minutes."""

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    true_labels = _mapped_sequence(y_true)
    pred_labels = _mapped_sequence(y_pred)

    true_rem = sum(label == REM for label in true_labels) * epoch_seconds / 60.0
    pred_rem = sum(label == REM for label in pred_labels) * epoch_seconds / 60.0
    true_tst = sum(label in (NREM, REM) for label in true_labels) * epoch_seconds / 60.0
    pred_tst = sum(label in (NREM, REM) for label in pred_labels) * epoch_seconds / 60.0

    return {
        "rem_duration_error_minutes": pred_rem - true_rem,
        "total_sleep_time_error_minutes": pred_tst - true_tst,
        "true_rem_minutes": true_rem,
        "predicted_rem_minutes": pred_rem,
        "true_tst_minutes": true_tst,
        "predicted_tst_minutes": pred_tst,
    }


def summarize_sleep_stage_metrics(y_true: Sequence[object], y_pred: Sequence[object]) -> dict[str, object]:
    """Bundle the primary metrics used by the project."""

    return {
        "macro_f1": macro_f1(y_true, y_pred),
        "per_class": per_class_metrics(y_true, y_pred),
        "confusion": confusion_counts(y_true, y_pred),
        "durations": duration_errors(y_true, y_pred),
    }
