from datetime import datetime, timedelta

import pytest

from src.constants import DREAMT, MESA
from src.datasets.harmonized import (
    HarmonizedEpochCollection,
    assert_final_test_is_dreamt,
    assert_participant_level_split,
)
from src.schemas import HarmonizedEpoch


def _epoch(dataset_id: str, participant_id: str, split: str) -> HarmonizedEpoch:
    start = datetime(2026, 1, 1)
    return HarmonizedEpoch(
        dataset_id=dataset_id,
        participant_id=participant_id,
        recording_id="night1",
        epoch_id=f"{participant_id}-{split}",
        start_time=start,
        end_time=start + timedelta(seconds=30),
        mapped_label="wake",
        split=split,
        available_signals=["hr"],
    )


def test_collection_counts_by_dataset_and_split() -> None:
    collection = HarmonizedEpochCollection(
        [_epoch(DREAMT, "d001", "train"), _epoch(DREAMT, "d002", "test")]
    )

    assert collection.participant_ids(DREAMT) == {"d001", "d002"}
    assert collection.split_counts()[(DREAMT, "train")] == 1


def test_final_test_split_must_be_dreamt_only() -> None:
    with pytest.raises(ValueError, match="DREAMT-only"):
        assert_final_test_is_dreamt([_epoch(MESA, "m001", "test")])


def test_participant_level_split_rejects_cross_split_leakage() -> None:
    records = [
        {"dataset_id": DREAMT, "participant_id": "d001", "split": "train"},
        {"dataset_id": DREAMT, "participant_id": "d001", "split": "validation"},
    ]
    with pytest.raises(ValueError, match="appears in both"):
        assert_participant_level_split(records)
