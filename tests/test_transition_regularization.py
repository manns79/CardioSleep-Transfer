from src.transition_regularization import transition_count_matrix, transition_regularization_loss


def test_transition_penalty_prefers_plausible_progression() -> None:
    plausible = ["wake", "wake", "nrem", "nrem", "rem", "rem"]
    abrupt = ["wake", "rem", "nrem", "wake", "rem", "wake"]

    assert transition_regularization_loss(plausible) < transition_regularization_loss(abrupt)


def test_transition_count_matrix_can_normalize_rows() -> None:
    matrix = transition_count_matrix(["wake", "nrem", "nrem"], normalize=True)

    assert matrix["wake"]["nrem"] == 1.0
    assert matrix["nrem"]["nrem"] == 1.0
