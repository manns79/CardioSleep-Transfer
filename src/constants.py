"""Project-wide constants and label mapping helpers."""

from __future__ import annotations

from typing import Final

DREAMT: Final = "dreamt"
MESA: Final = "mesa"
SHHS: Final = "shhs"

DATASET_IDS: Final = (DREAMT, MESA, SHHS)

TRAIN: Final = "train"
VALIDATION: Final = "validation"
TEST: Final = "test"

SPLITS: Final = (TRAIN, VALIDATION, TEST)

WAKE: Final = "wake"
NREM: Final = "nrem"
REM: Final = "rem"

SLEEP_LABELS: Final = (WAKE, NREM, REM)

EPOCH_SECONDS: Final = 30
SEQUENCE_EPOCHS: Final = 61

DREAMT_CV_SIGNALS: Final = ("bvp", "ibi", "hr")
OPTIONAL_MOVEMENT_SIGNALS: Final = ("acc", "activity", "movement")
CARDIOVASCULAR_COMPATIBLE_SIGNALS: Final = DREAMT_CV_SIGNALS

RAW_STAGE_TO_THREE_CLASS: Final = {
    "0": WAKE,
    "w": WAKE,
    "wake": WAKE,
    "awake": WAKE,
    "1": NREM,
    "2": NREM,
    "3": NREM,
    "4": NREM,
    "n1": NREM,
    "n2": NREM,
    "n3": NREM,
    "n4": NREM,
    "stage1": NREM,
    "stage2": NREM,
    "stage3": NREM,
    "stage4": NREM,
    "nrem": NREM,
    "nr": NREM,
    "nonrem": NREM,
    "nonremsleep": NREM,
    "5": REM,
    "r": REM,
    "rem": REM,
    "remsleep": REM,
    "stage5": REM,
}


def normalize_token(value: object) -> str:
    """Normalize a raw stage or channel token for stable dictionary lookup."""

    return str(value).strip().lower().replace(" ", "").replace("-", "").replace("_", "")


def map_sleep_stage_to_three_class(raw_stage: object) -> str:
    """Map raw sleep-stage labels into Wake, Non-REM, and REM classes."""

    token = normalize_token(raw_stage)
    if token not in RAW_STAGE_TO_THREE_CLASS:
        raise ValueError(f"Unsupported sleep-stage label: {raw_stage!r}")
    return RAW_STAGE_TO_THREE_CLASS[token]


def normalize_dataset_id(dataset_id: str) -> str:
    """Return a normalized dataset identifier and validate that it is supported."""

    normalized = normalize_token(dataset_id)
    if normalized not in DATASET_IDS:
        raise ValueError(f"Unsupported dataset_id {dataset_id!r}; expected one of {DATASET_IDS}")
    return normalized


def normalize_split(split: str) -> str:
    """Return a normalized split name and validate that it is supported."""

    normalized = normalize_token(split)
    if normalized == "val":
        normalized = VALIDATION
    if normalized not in SPLITS:
        raise ValueError(f"Unsupported split {split!r}; expected one of {SPLITS}")
    return normalized
