import pytest

from src.constants import TEST, TRAIN, VALIDATION
from src.splits import make_dreamt_split, split_participants_by_fraction


def test_make_dreamt_split_uses_recommended_counts() -> None:
    split = make_dreamt_split([f"p{i:03d}" for i in range(100)], seed=7)

    assert len(split.train) == 60
    assert len(split.validation) == 20
    assert len(split.test) == 20
    assert set(split.train).isdisjoint(split.validation)
    assert set(split.train).isdisjoint(split.test)
    assert set(split.validation).isdisjoint(split.test)


def test_split_mapping_marks_each_participant_once() -> None:
    split = split_participants_by_fraction(range(10), seed=1)
    mapping = split.as_mapping()

    assert set(mapping.values()) == {TRAIN, VALIDATION, TEST}
    assert len(mapping) == 10


def test_dreamt_split_requires_100_participants() -> None:
    with pytest.raises(ValueError):
        make_dreamt_split(range(99))
