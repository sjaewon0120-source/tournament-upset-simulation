import numpy as np
import pytest

from upsetsim.tournament import (
    exact_win_probabilities,
    probability_matrix,
    simulate_importance,
    simulate_naive,
)


def four_team_matrix():
    # hand-made probabilities, P[i, j] + P[j, i] = 1
    P = np.full((4, 4), 0.5)
    P[0, 1], P[1, 0] = 0.8, 0.2
    P[2, 3], P[3, 2] = 0.6, 0.4
    P[0, 2], P[2, 0] = 0.7, 0.3
    P[0, 3], P[3, 0] = 0.9, 0.1
    P[1, 2], P[2, 1] = 0.4, 0.6
    P[1, 3], P[3, 1] = 0.5, 0.5
    return P


def test_two_teams_exact_equals_match_probability():
    P = probability_matrix([2000, 1800])
    assert exact_win_probabilities(P) == pytest.approx([P[0, 1], P[1, 0]])


def test_four_teams_by_hand():
    # Team 1 must beat 0 (0.2), then 2 (0.4 * 0.6) or 3 (0.5 * 0.4)
    exact = exact_win_probabilities(four_team_matrix())
    assert exact[1] == pytest.approx(0.2 * (0.6 * 0.4 + 0.4 * 0.5))


def test_exact_probabilities_add_up_to_one():
    P = probability_matrix(np.linspace(2200, 1700, 16))
    assert exact_win_probabilities(P).sum() == pytest.approx(1.0)


def test_bracket_size_must_be_power_of_two():
    with pytest.raises(ValueError):
        exact_win_probabilities(np.full((6, 6), 0.5))


def test_same_seed_same_result():
    P = four_team_matrix()
    a = simulate_naive(P, 1, 500, np.random.default_rng(7))
    b = simulate_naive(P, 1, 500, np.random.default_rng(7))
    assert np.array_equal(a, b)


def test_naive_values_are_zero_or_one():
    values = simulate_naive(four_team_matrix(), 1, 1000, np.random.default_rng(1))
    assert set(np.unique(values)) <= {0.0, 1.0}


def test_naive_estimate_close_to_exact():
    P = four_team_matrix()
    exact = exact_win_probabilities(P)[1]
    values = simulate_naive(P, 1, 200_000, np.random.default_rng(2))
    se = values.std(ddof=1) / np.sqrt(values.size)
    assert abs(values.mean() - exact) < 4 * se


def test_importance_sampling_is_unbiased():
    P = probability_matrix(np.linspace(2200, 1700, 16))
    exact = exact_win_probabilities(P)[15]
    values = simulate_importance(P, 15, 200_000, np.random.default_rng(3), 0.5)
    se = values.std(ddof=1) / np.sqrt(values.size)
    assert abs(values.mean() - exact) < 4 * se


def test_importance_sampling_beats_naive_for_rare_event():
    P = probability_matrix(np.linspace(2200, 1700, 16))
    naive = simulate_naive(P, 15, 20_000, np.random.default_rng(4))
    weighted = simulate_importance(P, 15, 20_000, np.random.default_rng(4), 0.5)
    assert weighted.std(ddof=1) < naive.std(ddof=1)


def test_no_change_of_model_gives_weights_of_one():
    # q equal to p for every match: importance sampling is naive sampling
    P = four_team_matrix()
    values = simulate_importance(P, 0, 1000, np.random.default_rng(5), target_win_prob=0.0)
    assert set(np.unique(values)) <= {0.0, 1.0}
