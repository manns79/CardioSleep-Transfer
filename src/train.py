"""Training-plan objects for two-stage transfer learning."""

from __future__ import annotations

from dataclasses import dataclass

from src.constants import DREAMT, MESA, SHHS, TEST, TRAIN, VALIDATION


@dataclass(frozen=True)
class TrainingStage:
    name: str
    train_datasets: tuple[str, ...]
    train_split: str
    validation_datasets: tuple[str, ...]
    validation_split: str
    selection_dataset: str
    selection_metric: str = "macro_f1"


@dataclass(frozen=True)
class TwoStageTrainingPlan:
    pretraining: TrainingStage
    fine_tuning: TrainingStage
    final_test_dataset: str = DREAMT
    final_test_split: str = TEST


def default_two_stage_plan() -> TwoStageTrainingPlan:
    """Return the recommended DREAMT-aware transfer-learning plan."""

    return TwoStageTrainingPlan(
        pretraining=TrainingStage(
            name="source_balanced_pretraining",
            train_datasets=(DREAMT, MESA, SHHS),
            train_split=TRAIN,
            validation_datasets=(DREAMT, MESA, SHHS),
            validation_split=VALIDATION,
            selection_dataset=DREAMT,
        ),
        fine_tuning=TrainingStage(
            name="dreamt_finetuning",
            train_datasets=(DREAMT,),
            train_split=TRAIN,
            validation_datasets=(DREAMT,),
            validation_split=VALIDATION,
            selection_dataset=DREAMT,
        ),
    )


def assert_dreamt_only_finetuning(plan: TwoStageTrainingPlan) -> None:
    """Ensure the second training stage cannot accidentally include auxiliary sources."""

    if plan.fine_tuning.train_datasets != (DREAMT,):
        raise ValueError("Fine-tuning must train on DREAMT participants only")
    if plan.fine_tuning.validation_datasets != (DREAMT,):
        raise ValueError("Fine-tuning validation must use DREAMT participants only")
    if plan.final_test_dataset != DREAMT:
        raise ValueError("Final test dataset must be DREAMT")
