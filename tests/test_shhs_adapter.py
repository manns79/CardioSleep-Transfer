from datetime import datetime, timedelta

from src.datasets.shhs import SHHSAdapter


def test_shhs_adapter_maps_rr_interval_to_ibi() -> None:
    start = datetime(2026, 1, 1)
    epoch = SHHSAdapter().adapt_epoch(
        {
            "participant_id": "s001",
            "recording_id": "visit1",
            "epoch_id": 0,
            "start_time": start,
            "end_time": start + timedelta(seconds=30),
            "stage": "N3",
            "split": "train",
            "available_signals": ["RR_interval", "HR", "PPG"],
        }
    )

    assert epoch.dataset_id == "shhs"
    assert epoch.mapped_label == "nrem"
    assert epoch.available_signals == ("ibi", "hr", "bvp")
