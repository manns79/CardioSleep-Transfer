from datetime import datetime, timedelta

import pytest

from src.schemas import HarmonizedEpoch


def test_harmonized_epoch_round_trip() -> None:
    start = datetime(2026, 1, 1, 0, 0, 0)
    epoch = HarmonizedEpoch(
        dataset_id="DREAMT",
        participant_id="p001",
        recording_id="night1",
        epoch_id=0,
        start_time=start,
        end_time=start + timedelta(seconds=30),
        mapped_label="N2",
        split="val",
        available_signals=["BVP", "IBI", "HR", "HR"],
        source_metadata={"file": "fixture"},
    )

    assert epoch.dataset_id == "dreamt"
    assert epoch.mapped_label == "nrem"
    assert epoch.split == "validation"
    assert epoch.available_signals == ("bvp", "ibi", "hr")
    assert HarmonizedEpoch.from_record(epoch.to_record()).key == epoch.key


def test_harmonized_epoch_requires_30_seconds() -> None:
    start = datetime(2026, 1, 1, 0, 0, 0)
    with pytest.raises(ValueError, match="30s epoch"):
        HarmonizedEpoch(
            dataset_id="dreamt",
            participant_id="p001",
            recording_id="night1",
            epoch_id=0,
            start_time=start,
            end_time=start + timedelta(seconds=29),
            mapped_label="wake",
            split="train",
        )
