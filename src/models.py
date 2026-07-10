"""Model configuration for the carried-over MSResCNN-MLP-TCN family."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.constants import DREAMT_CV_SIGNALS, SEQUENCE_EPOCHS


@dataclass(frozen=True)
class MSResCNNConfig:
    input_signals: tuple[str, ...] = DREAMT_CV_SIGNALS
    channels: tuple[int, ...] = (32, 64, 128)
    kernel_sizes: tuple[int, ...] = (7, 11, 15)
    dropout: float = 0.10


@dataclass(frozen=True)
class MLPConfig:
    hidden_units: tuple[int, ...] = (128, 64)
    dropout: float = 0.20


@dataclass(frozen=True)
class TCNConfig:
    sequence_epochs: int = SEQUENCE_EPOCHS
    channels: tuple[int, ...] = (128, 128, 128)
    kernel_size: int = 3
    dilations: tuple[int, ...] = (1, 2, 4)
    dropout: float = 0.20


@dataclass(frozen=True)
class TransitionRegularizationConfig:
    weight: float = 0.05
    warmup_epochs: int = 5


@dataclass(frozen=True)
class CardioSleepTransferConfig:
    encoder: MSResCNNConfig = field(default_factory=MSResCNNConfig)
    feature_mlp: MLPConfig = field(default_factory=MLPConfig)
    sequence_head: TCNConfig = field(default_factory=TCNConfig)
    transition_regularization: TransitionRegularizationConfig = field(
        default_factory=TransitionRegularizationConfig
    )
    n_classes: int = 3


def make_default_model_config() -> CardioSleepTransferConfig:
    """Return the default model specification for initial experiments."""

    return CardioSleepTransferConfig()


def validate_model_config(config: CardioSleepTransferConfig) -> None:
    """Validate core model assumptions before training."""

    if config.sequence_head.sequence_epochs != SEQUENCE_EPOCHS:
        raise ValueError(f"Expected {SEQUENCE_EPOCHS}-epoch sequence head")
    if config.n_classes != 3:
        raise ValueError("This project scaffold expects three sleep-stage classes")
    if config.transition_regularization.weight < 0:
        raise ValueError("transition regularization weight must be non-negative")
