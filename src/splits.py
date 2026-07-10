"""Participant-level split helpers."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import Iterable

from src.constants import TEST, TRAIN, VALIDATION


@dataclass(frozen=True)
class ParticipantSplit:
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]

    def as_mapping(self) -> dict[str, str]:
        mapping: dict[str, str] = {}
        for split_name, participant_ids in (
            (TRAIN, self.train),
            (VALIDATION, self.validation),
            (TEST, self.test),
        ):
            for participant_id in participant_ids:
                if participant_id in mapping:
                    raise ValueError(f"Participant {participant_id!r} appears in multiple splits")
                mapping[participant_id] = split_name
        return mapping


def _unique_participants(participant_ids: Iterable[object]) -> list[str]:
    unique = sorted({str(participant_id) for participant_id in participant_ids})
    if not unique:
        raise ValueError("At least one participant is required")
    return unique


def split_participants_by_count(
    participant_ids: Iterable[object],
    train_count: int,
    validation_count: int,
    test_count: int,
    seed: int = 13,
) -> ParticipantSplit:
    """Create deterministic participant-level train/validation/test splits."""

    participants = _unique_participants(participant_ids)
    expected = train_count + validation_count + test_count
    if len(participants) != expected:
        raise ValueError(f"Expected {expected} participants, got {len(participants)}")

    rng = Random(seed)
    rng.shuffle(participants)
    train = tuple(sorted(participants[:train_count]))
    validation = tuple(sorted(participants[train_count : train_count + validation_count]))
    test = tuple(sorted(participants[train_count + validation_count :]))
    return ParticipantSplit(train=train, validation=validation, test=test)


def make_dreamt_split(participant_ids: Iterable[object], seed: int = 13) -> ParticipantSplit:
    """Create the recommended 60/20/20 frozen DREAMT split."""

    return split_participants_by_count(
        participant_ids,
        train_count=60,
        validation_count=20,
        test_count=20,
        seed=seed,
    )


def split_participants_by_fraction(
    participant_ids: Iterable[object],
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
    seed: int = 13,
) -> ParticipantSplit:
    """Create participant-level splits for auxiliary datasets."""

    participants = _unique_participants(participant_ids)
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0 <= validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train_fraction + validation_fraction must be less than 1")

    rng = Random(seed)
    rng.shuffle(participants)
    n_total = len(participants)
    n_train = max(1, int(n_total * train_fraction))
    n_validation = max(1, int(n_total * validation_fraction)) if n_total >= 3 else 0
    if n_train + n_validation >= n_total:
        n_validation = max(0, n_total - n_train - 1)

    train = tuple(sorted(participants[:n_train]))
    validation = tuple(sorted(participants[n_train : n_train + n_validation]))
    test = tuple(sorted(participants[n_train + n_validation :]))
    return ParticipantSplit(train=train, validation=validation, test=test)
