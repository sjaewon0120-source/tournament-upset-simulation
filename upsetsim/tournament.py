import random

from upsetsim.elo import win_probability


def play_match(elo_a, elo_b, rng):
    """Play one match. Returns True if team A wins."""
    return rng.random() < win_probability(elo_a, elo_b)


if __name__ == "__main__":
    rng = random.Random(1)  # fixed seed: same random numbers in every run
    for n in [10, 100, 10_000]:
        wins = 0
        for _ in range(n):
            if play_match(1866, 2229, rng):  # Egypt vs Argentina
                wins += 1
        print(f"{n} matches: Egypt wins {wins}, share {wins / n:.3f}")
