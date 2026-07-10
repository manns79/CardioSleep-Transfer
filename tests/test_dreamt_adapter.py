from datetime import datetime, timedelta

from src.datasets.dreamt import DREAMTAdapter


def test_dreamt_adapter_preserves_target_cardiovascular_signals() -> None:
    start = datetime(2026, 1, 1)
    epoch = DREAMTAdapter().adapt_epoch(
        {
            "participant_id": "d001",
            "recording_id": "night1",
            "epoch_id": 10,
            "start_time": start,
            "end_time": start + timedelta(seconds=30),
            "label": "REM",
            "split": "train",
            "available_signals": ["BVP", "IBI", "HR", "ACC"],
        }
    )

    assert epoch.dataset_id == "dreamt"
    assert epoch.mapped_label == "rem"
    assert epoch.available_signals == ("bvp", "ibi", "hr", "movement")
    assert DREAMTAdapter().cardiovascular_signals(["BVP", "IBI", "HR", "ACC"]) == (
        "bvp",
        "ibi",
        "hr",
    )
