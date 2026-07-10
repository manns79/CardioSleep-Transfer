"""Plotting helpers kept optional so core tests do not require matplotlib."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from src.constants import SLEEP_LABELS


def plot_confusion_matrix(confusion: Mapping[str, Mapping[str, int]], labels: Sequence[str] = SLEEP_LABELS):
    """Plot a confusion matrix and return the matplotlib axis."""

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Install the notebooks extra to use plotting helpers") from exc

    matrix = [[confusion[true_label][pred_label] for pred_label in labels] for true_label in labels]
    _, ax = plt.subplots(figsize=(4, 4))
    image = ax.imshow(matrix, cmap="Blues")
    ax.figure.colorbar(image, ax=ax)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    return ax
