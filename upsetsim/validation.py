"""Does Elo predict World Cup matches well? (lecture 09: bootstrap)

For every past World Cup match we know the expected score of the
favourite (computed only from earlier matches) and the actual score
(win 1, draw 0.5, loss 0). If the model is well calibrated, the mean
actual score equals the mean expected score. A bootstrap over matches
gives an interval for the difference.
"""

import numpy as np


def favourite_scores(history, first_year, last_year):
    """Arrays (expected, actual) from the favourite's point of view."""
    expected, actual = [], []
    for match in history:
        if not first_year <= match["date"].year <= last_year:
            continue
        e_home, a_home = match["expected_home"], match["actual_home"]
        if e_home >= 0.5:
            expected.append(e_home)
            actual.append(a_home)
        else:
            expected.append(1 - e_home)
            actual.append(1 - a_home)
    return np.array(expected), np.array(actual)


def bootstrap_mean_difference(expected, actual, rng, resamples):
    """Bootstrap the mean of (actual - expected), resampling whole matches."""
    n = expected.size
    differences = actual - expected
    means = np.empty(resamples)
    for b in range(resamples):
        indices = rng.integers(0, n, size=n)
        means[b] = differences[indices].mean()
    return means


def calibration_table(expected, actual, edges):
    """Mean expected vs mean actual score in bins of the expected score."""
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (expected >= low) & (expected < high)
        if mask.any():
            rows.append(
                {
                    "bin_low": low,
                    "bin_high": high,
                    "matches": int(mask.sum()),
                    "mean_expected": float(expected[mask].mean()),
                    "mean_actual": float(actual[mask].mean()),
                }
            )
    return rows
