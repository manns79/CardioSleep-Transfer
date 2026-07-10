import pytest

from src.constants import NREM, REM, WAKE, map_sleep_stage_to_three_class


def test_label_mapping_collapses_aasm_stages() -> None:
    assert map_sleep_stage_to_three_class("Wake") == WAKE
    assert map_sleep_stage_to_three_class("N1") == NREM
    assert map_sleep_stage_to_three_class("N2") == NREM
    assert map_sleep_stage_to_three_class("N3") == NREM
    assert map_sleep_stage_to_three_class("REM") == REM


def test_label_mapping_supports_nsrr_numeric_codes() -> None:
    assert map_sleep_stage_to_three_class(0) == WAKE
    assert map_sleep_stage_to_three_class(4) == NREM
    assert map_sleep_stage_to_three_class(5) == REM


def test_label_mapping_rejects_unscored_epochs() -> None:
    with pytest.raises(ValueError):
        map_sleep_stage_to_three_class("unscored")
