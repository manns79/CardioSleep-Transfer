import pytest

from src.constants import DREAMT_CV_SIGNALS, SEQUENCE_EPOCHS
from src.models import CardioSleepTransferConfig, TCNConfig, make_default_model_config, validate_model_config
from src.train import assert_dreamt_only_finetuning, default_two_stage_plan


def test_default_model_config_matches_project_assumptions() -> None:
    config = make_default_model_config()

    assert config.encoder.input_signals == DREAMT_CV_SIGNALS
    assert config.sequence_head.sequence_epochs == SEQUENCE_EPOCHS
    assert config.n_classes == 3
    validate_model_config(config)


def test_model_config_rejects_wrong_sequence_length() -> None:
    config = CardioSleepTransferConfig(sequence_head=TCNConfig(sequence_epochs=31))

    with pytest.raises(ValueError, match="61-epoch"):
        validate_model_config(config)


def test_training_plan_enforces_dreamt_only_finetuning() -> None:
    plan = default_two_stage_plan()

    assert plan.pretraining.train_datasets == ("dreamt", "mesa", "shhs")
    assert plan.fine_tuning.train_datasets == ("dreamt",)
    assert_dreamt_only_finetuning(plan)
