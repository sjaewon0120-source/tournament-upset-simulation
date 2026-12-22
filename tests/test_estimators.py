import math

import numpy as np
import pytest

from upsetsim.estimators import effective_sample_size, required_n, summarize
from upsetsim.inputs import perturb_ratings
from upsetsim.validation import bootstrap_mean_difference, favourite_scores


def test_summarize_three_hits_in_ten():
    s = summarize([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    assert s["estimate"] == pytest.approx(0.3)
    assert s["se"] == pytest.approx(np.std([1] * 3 + [0] * 7, ddof=1) / math.sqrt(10))
    assert s["hits"] == 3


def test_required_n_example_from_lecture_07():
    # N = 100, SE 0.04, wanted SE 0.01 -> 16 times as many values
    assert required_n(100, 0.04, 0.01) == 1600


def test_zero_se_gives_no_budget_promise():
    assert required_n(1000, 0.0, 0.01) == math.inf


def test_effective_sample_size():
    assert effective_sample_size([1, 1, 1, 1]) == pytest.approx(4)
    assert effective_sample_size([4, 0, 0, 0]) == pytest.approx(1)


def test_perturbation_stays_inside_triangle():
    ratings = np.full(1000, 1800.0)
    perturbed = perturb_ratings(ratings, np.random.default_rng(0), -50, 0, 50)
    assert perturbed.min() >= 1750 and perturbed.max() <= 1850


def test_favourite_view_flips_underdog_home_team():
    from datetime import date
    history = [{"date": date(2010, 6, 1), "expected_home": 0.3, "actual_home": 0.0}]
    expected, actual = favourite_scores(history, 2000, 2020)
    assert expected[0] == pytest.approx(0.7) and actual[0] == pytest.approx(1.0)


def test_bootstrap_of_constant_difference_is_constant():
    expected = np.array([0.6, 0.7, 0.8])
    actual = expected + 0.1
    means = bootstrap_mean_difference(expected, actual, np.random.default_rng(0), 50)
    assert np.allclose(means, 0.1)
