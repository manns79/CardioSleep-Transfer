from collections import Counter

from src.source_sampling import compute_source_weights, source_balanced_indices


def test_source_balanced_indices_equalize_sources_with_replacement() -> None:
    records = [{"dataset_id": "dreamt"}] * 2 + [{"dataset_id": "mesa"}] * 5

    indices = source_balanced_indices(records, replacement=True, seed=3)
    sampled_sources = Counter(records[index]["dataset_id"] for index in indices)

    assert sampled_sources == {"dreamt": 5, "mesa": 5}


def test_source_weights_are_inverse_frequency() -> None:
    records = [{"dataset_id": "dreamt"}] * 2 + [{"dataset_id": "shhs"}] * 4

    weights = compute_source_weights(records)

    assert weights[:2] == [0.5, 0.5]
    assert weights[2:] == [0.25, 0.25, 0.25, 0.25]
