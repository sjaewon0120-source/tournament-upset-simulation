import random

from upsetsim.elo import win_probability

# Round of 16 of the World Cup 2026, in bracket order: neighbours play each other.
# Elo ratings before the round of 16, rounded.
ELO = {
    "Canada": 1874, "Morocco": 2026,
    "Paraguay": 1911, "France": 2198,
    "Portugal": 2079, "Spain": 2225,
    "United States": 1894, "Belgium": 1990,
    "Brazil": 2117, "Norway": 2003,
    "Mexico": 2046, "England": 2118,
    "Argentina": 2229, "Egypt": 1866,
    "Switzerland": 2017, "Colombia": 2094,
}


def play_match(elo_a, elo_b, rng):
    """Play one match. Returns True if team A wins."""
    return rng.random() < win_probability(elo_a, elo_b)


def play_round(teams, rng):
    """Neighbours play each other. Returns the list of winners."""
    winners = []
    for i in range(0, len(teams), 2):
        a, b = teams[i], teams[i + 1]
        if play_match(ELO[a], ELO[b], rng):
            winners.append(a)
        else:
            winners.append(b)
    return winners


if __name__ == "__main__":
    rng = random.Random(1)  # fixed seed: same random numbers in every run
    teams = list(ELO)
    while len(teams) > 1:
        teams = play_round(teams, rng)
        print(len(teams), "left:", ", ".join(teams))
