from src.error_analysis import macro_f1_near_and_away_from_transitions, transition_boundary_mask
from src.evaluate import duration_errors, macro_f1, participant_macro_f1, per_class_metrics


def test_macro_f1_and_per_class_metrics() -> None:
    y_true = ["wake", "nrem", "rem", "rem"]
    y_pred = ["wake", "nrem", "wake", "rem"]

    metrics = per_class_metrics(y_true, y_pred)

    assert metrics["wake"]["precision"] == 0.5
    assert metrics["rem"]["recall"] == 0.5
    assert round(macro_f1(y_true, y_pred), 6) == round((2 / 3 + 1.0 + 2 / 3) / 3, 6)


def test_participant_macro_f1_distribution() -> None:
    scores = participant_macro_f1(
        ["wake", "nrem", "rem", "wake"],
        ["wake", "wake", "rem", "wake"],
        ["p1", "p1", "p2", "p2"],
    )

    assert set(scores) == {"p1", "p2"}
    assert scores["p2"] == 2 / 3


def test_duration_errors_report_rem_and_tst_minutes() -> None:
    errors = duration_errors(["wake", "nrem", "rem"], ["wake", "rem", "rem"])

    assert errors["rem_duration_error_minutes"] == 0.5
    assert errors["total_sleep_time_error_minutes"] == 0.0


def test_transition_boundary_analysis_splits_near_and_away() -> None:
    y_true = ["wake", "wake", "nrem", "nrem", "rem", "rem"]
    y_pred = ["wake", "wake", "wake", "nrem", "rem", "wake"]

    mask = transition_boundary_mask(y_true, radius=0)
    scores = macro_f1_near_and_away_from_transitions(y_true, y_pred, radius=0)

    assert mask == [False, True, True, True, True, False]
    assert set(scores) == {"near_transition_macro_f1", "away_from_transition_macro_f1"}
