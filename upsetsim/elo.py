def win_probability(elo_a, elo_b):
    """Probability that team A beats team B, from their Elo ratings."""
    return 1 / (1 + 10 ** ((elo_b - elo_a) / 400))


if __name__ == "__main__":
    print("Equal teams:       ", win_probability(1800, 1800))
    print("Egypt vs Argentina:", win_probability(1866, 2229))
