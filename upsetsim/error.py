import math
import random

from upsetsim.tournament import count_titles


def standard_error(share, n):
    """Typical distance between a simulated share and the true probability."""
    return math.sqrt(share * (1 - share) / n)


def needed_runs(n, se, wanted_se):
    """How many runs we need, planned from a first run with n runs."""
    return math.ceil(n * (se / wanted_se) ** 2)


if __name__ == "__main__":
    rng = random.Random(1)  # fixed seed: same random numbers in every run
    for n in [1000, 10_000, 100_000]:
        share = count_titles("Egypt", n, rng) / n
        se = standard_error(share, n)
        low, high = share - 1.96 * se, share + 1.96 * se
        print(f"n = {n}: share {share:.5f}, SE {se:.5f}, 95% interval {low:.5f} to {high:.5f}")

    # Goal: the error should be at most 5% of the share (uses the last run above).
    print("Runs needed:", needed_runs(n, se, wanted_se=0.05 * share))
