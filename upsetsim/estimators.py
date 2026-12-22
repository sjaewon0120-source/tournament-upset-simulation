"""Turn simulated values into an honest result (lectures 05, 07, 14)."""

import math

import numpy as np

Z_95 = 1.96


def summarize(values):
    """Mean, standard error and 95% interval of one run of N values."""
    values = np.asarray(values, dtype=float)
    n = values.size
    mean = values.mean()
    se = values.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
    return {
        "n": n,
        "estimate": mean,
        "se": se,
        "ci_low": mean - Z_95 * se,
        "ci_high": mean + Z_95 * se,
        "hits": int(np.count_nonzero(values)),
    }


def required_n(pilot_n, pilot_se, target_se):
    """N_new ~ N_pilot * (SE_pilot / SE_target)^2, rounded up (lecture 07)."""
    if pilot_se <= 0:
        return math.inf  # a SE of zero from zero hits proves nothing (lecture 14)
    return math.ceil(pilot_n * (pilot_se / target_se) ** 2)


def effective_sample_size(weights):
    """Kish effective sample size of importance weights.

    Close to N: weights are balanced. Much smaller than N: a few extreme
    weights dominate, a warning sign of an unstable result (lecture 14).
    """
    weights = np.asarray(weights, dtype=float)
    total = weights.sum()
    if total == 0:
        return 0.0
    return total**2 / np.sum(weights**2)
