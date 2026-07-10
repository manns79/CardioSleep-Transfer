from datetime import datetime, timedelta

from src.datasets.mesa import MESAAdapter


def test_mesa_adapter_maps_ecg_and_pleth_to_cardio_compatible_signals() -> None:
    start = datetime(2026, 1, 1)
    epoch = MESAAdapter().adapt_epoch(
        {
            "participant_id": "m001",
            "recording_id": "visit5",
            "epoch_id": 0,
            "start_time": start,
            "end_time": start + timedelta(seconds=30),
            "stage": 5,
            "split": "validation",
            "channel_names": ["ECG", "heart_rate", "Pleth"],
        }
    )

    assert epoch.dataset_id == "mesa"
    assert epoch.mapped_label == "rem"
    assert epoch.available_signals == ("ibi", "hr", "bvp")
