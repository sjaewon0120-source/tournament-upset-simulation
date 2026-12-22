"""Elo ratings for national football teams.

The rules follow the published method of the World Football Elo Ratings
(eloratings.net):

* expected score  W_e = 1 / (10 ** (-dr / 400) + 1),
  where dr is the rating difference plus 100 points for a home team
* K depends on the importance of the match (60 for World Cup finals,
  50 for continental finals, 40 for qualifiers and Nations League,
  30 for other tournaments, 20 for friendlies)
* K is multiplied by a goal-difference factor
* a match decided on penalties counts as a draw

We compute the ratings ourselves from the public results data in
data/raw, so every number can be reproduced from the repository.
"""

import csv
from datetime import date

CONTINENTAL_FINALS = {
    "UEFA Euro",
    "Copa América",
    "African Cup of Nations",
    "AFC Asian Cup",
    "Gold Cup",
    "CONCACAF Championship",
    "Oceania Nations Cup",
    "Confederations Cup",
}


def k_factor(tournament):
    """Weight of a match by its importance."""
    if tournament == "FIFA World Cup":
        return 60
    if tournament in CONTINENTAL_FINALS:
        return 50
    if "qualification" in tournament or "Nations League" in tournament:
        return 40
    if tournament == "Friendly":
        return 20
    return 30


def goal_multiplier(goal_difference):
    """Bigger wins move the rating more."""
    margin = abs(goal_difference)
    if margin <= 1:
        return 1.0
    if margin == 2:
        return 1.5
    return (11 + margin) / 8


def expected_score(rating_a, rating_b, home_advantage=0.0):
    """Expected score of team A against team B (win = 1, draw = 0.5)."""
    difference = rating_a + home_advantage - rating_b
    return 1.0 / (10 ** (-difference / 400) + 1.0)


def read_matches(path):
    """Read the results CSV into a list of dicts with typed fields."""
    matches = []
    with open(path, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["home_score"] in ("", "NA") or row["away_score"] in ("", "NA"):
                continue  # scheduled but not yet played
            matches.append(
                {
                    "date": date.fromisoformat(row["date"]),
                    "home": row["home_team"],
                    "away": row["away_team"],
                    "home_score": int(row["home_score"]),
                    "away_score": int(row["away_score"]),
                    "tournament": row["tournament"],
                    "neutral": row["neutral"].upper() == "TRUE",
                }
            )
    matches.sort(key=lambda match: match["date"])
    return matches


def compute_ratings(matches, cutoff, initial_rating=1500.0, home_advantage=100.0):
    """Run all matches strictly before `cutoff` through the Elo update.

    Returns (ratings, history). `history` holds every match with the
    pre-match ratings of both teams, which the validation (lecture 09) uses.
    """
    ratings = {}
    history = []
    for match in matches:
        if match["date"] >= cutoff:
            break
        home, away = match["home"], match["away"]
        r_home = ratings.get(home, initial_rating)
        r_away = ratings.get(away, initial_rating)
        advantage = 0.0 if match["neutral"] else home_advantage
        expected_home = expected_score(r_home, r_away, advantage)

        goal_difference = match["home_score"] - match["away_score"]
        if goal_difference > 0:
            actual_home = 1.0
        elif goal_difference < 0:
            actual_home = 0.0
        else:
            actual_home = 0.5  # also covers matches decided on penalties

        change = k_factor(match["tournament"]) * goal_multiplier(goal_difference) * (
            actual_home - expected_home
        )
        ratings[home] = r_home + change
        ratings[away] = r_away - change
        history.append(
            {
                **match,
                "home_rating_before": r_home,
                "away_rating_before": r_away,
                "expected_home": expected_home,
                "actual_home": actual_home,
            }
        )
    return ratings, history
