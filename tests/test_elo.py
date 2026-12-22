from datetime import date

import pytest

from upsetsim.elo import compute_ratings, expected_score, goal_multiplier, k_factor


def test_equal_ratings_give_one_half():
    assert expected_score(1800, 1800) == pytest.approx(0.5)


def test_expected_scores_add_up_to_one():
    assert expected_score(2000, 1800) + expected_score(1800, 2000) == pytest.approx(1.0)


def test_400_points_difference_is_ten_to_one():
    # 10^(400/400) = 10, so the stronger team expects 10/11
    assert expected_score(2200, 1800) == pytest.approx(10 / 11)


def test_home_advantage_counts_as_extra_points():
    assert expected_score(1800, 1900, home_advantage=100) == pytest.approx(0.5)


@pytest.mark.parametrize("difference, factor", [(0, 1.0), (1, 1.0), (-2, 1.5), (3, 14 / 8), (5, 2.0)])
def test_goal_multiplier(difference, factor):
    assert goal_multiplier(difference) == pytest.approx(factor)


def test_k_factor_by_importance():
    assert k_factor("FIFA World Cup") == 60
    assert k_factor("UEFA Euro") == 50
    assert k_factor("FIFA World Cup qualification") == 40
    assert k_factor("Friendly") == 20
    assert k_factor("King's Cup") == 30


def match(day, home, away, hs, as_, tournament="Friendly", neutral=True):
    return {"date": date(2020, 1, day), "home": home, "away": away, "home_score": hs,
            "away_score": as_, "tournament": tournament, "neutral": neutral}


def test_one_friendly_win_by_hand():
    # equal ratings: expected 0.5, K = 20, one goal: change = 20 * 1 * 0.5 = 10
    ratings, _ = compute_ratings([match(1, "A", "B", 1, 0)], cutoff=date(2021, 1, 1))
    assert ratings["A"] == pytest.approx(1510)
    assert ratings["B"] == pytest.approx(1490)


def test_draw_between_equal_teams_changes_nothing():
    ratings, _ = compute_ratings([match(1, "A", "B", 2, 2)], cutoff=date(2021, 1, 1))
    assert ratings["A"] == pytest.approx(1500)
    assert ratings["B"] == pytest.approx(1500)

def test_matches_on_or_after_cutoff_are_ignored():
    ratings, history = compute_ratings([match(5, "A", "B", 3, 0)], cutoff=date(2020, 1, 5))
    assert ratings == {} and history == []
