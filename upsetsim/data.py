"""Build the derived data in data/processed from the raw files (read only)."""

import csv
from datetime import date

from .config import project_path
from .elo import compute_ratings, read_matches


def build_processed_data(params):
    """Compute Elo ratings before the round of 16 and write two CSV files.

    Returns (teams, history): teams is a list of (name, rating) in bracket order.
    """
    data_cfg = params["data"]
    matches = read_matches(project_path(data_cfg["results_file"]))
    cutoff = date.fromisoformat(data_cfg["cutoff_date"])
    ratings, history = compute_ratings(
        matches,
        cutoff,
        initial_rating=data_cfg["initial_rating"],
        home_advantage=data_cfg["home_advantage"],
    )

    bracket = params["tournament"]["bracket"]
    missing = [team for team in bracket if team not in ratings]
    if missing:
        raise ValueError(f"teams without rating: {missing}")
    teams = [(team, ratings[team]) for team in bracket]

    processed = project_path("data/processed")
    processed.mkdir(parents=True, exist_ok=True)
    with open(processed / "elo_round_of_16.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["bracket_position", "team", "elo_before_round_of_16"])
        for position, (team, rating) in enumerate(teams):
            writer.writerow([position, team, f"{rating:.1f}"])

    world_cup = [m for m in history if m["tournament"] == "FIFA World Cup"]
    with open(processed / "world_cup_matches_with_elo.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["date", "home", "away", "home_score", "away_score", "neutral",
             "home_rating_before", "away_rating_before", "expected_home", "actual_home"]
        )
        for m in world_cup:
            writer.writerow(
                [m["date"].isoformat(), m["home"], m["away"], m["home_score"], m["away_score"],
                 m["neutral"], f"{m['home_rating_before']:.1f}", f"{m['away_rating_before']:.1f}",
                 f"{m['expected_home']:.4f}", m["actual_home"]]
            )
    return teams, world_cup
