"""Run the whole study: python -m upsetsim [--output reports]

Every table and figure in reports/ is written by this command.
"""

import argparse
import csv
import hashlib
import json
import platform
from importlib import metadata
from pathlib import Path

import numpy as np

from . import plots
from .config import PROJECT_ROOT, load_parameters
from .data import build_processed_data
from .estimators import effective_sample_size, required_n, summarize
from .inputs import input_uncertainty
from .tournament import (
    exact_win_probabilities,
    probability_matrix,
    simulate_importance,
    simulate_naive,
)
from .validation import bootstrap_mean_difference, calibration_table, favourite_scores


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})


def choose_target(teams, setting):
    if setting == "auto":
        return int(np.argmin([rating for _, rating in teams]))
    return [name for name, _ in teams].index(setting)


def compare_estimators(P, target, exact, budgets, replications, q, rng_streams):
    """For each budget: R independent runs of each method (lecture 05, 11)."""
    rows = []
    for budget in budgets:
        for method in ("naive", "importance"):
            estimates, ses, zero_runs, covered, ess = [], [], 0, 0, []
            for _ in range(replications):
                rng = np.random.default_rng(next(rng_streams))
                if method == "naive":
                    values = simulate_naive(P, target, budget, rng)
                else:
                    values = simulate_importance(P, target, budget, rng, q)
                s = summarize(values)
                estimates.append(s["estimate"])
                ses.append(s["se"])
                zero_runs += s["hits"] == 0
                covered += s["ci_low"] <= exact <= s["ci_high"]
                ess.append(effective_sample_size(values))
            rows.append(
                {
                    "method": method,
                    "budget": budget,
                    "replications": replications,
                    "mean_estimate": float(np.mean(estimates)),
                    "sd_of_estimates": float(np.std(estimates, ddof=1)),
                    "mean_reported_se": float(np.mean(ses)),
                    "share_runs_with_zero_hits": zero_runs / replications,
                    "ci_coverage_of_exact": covered / replications,
                    "mean_effective_sample_size": float(np.mean(ess)),
                    "exact": exact,
                }
            )
    return rows


def run_metadata(params, output):
    model_files = sorted((PROJECT_ROOT / "upsetsim").glob("*.py"))
    digest = hashlib.sha256(b"".join(f.read_bytes() for f in model_files)).hexdigest()
    packages = {}
    for name in ("numpy", "matplotlib"):
        packages[name] = metadata.version(name)
    return {
        "python": platform.python_version(),
        "packages": packages,
        "model_sha256": digest,
        "parameters": params,
        "output": str(output),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="reports", help="folder for tables and figures")
    parser.add_argument("--parameters", default=None, help="path to parameter.toml")
    args = parser.parse_args(argv)

    params = load_parameters(args.parameters)
    output = Path(args.output)
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    (output / "figures").mkdir(parents=True, exist_ok=True)

    # One seed, many independent streams (lecture 03 and 05).
    root = np.random.SeedSequence(params["general"]["seed"])
    seed_pilot, seed_compare, seed_inputs, seed_boot = root.spawn(4)
    compare_streams = iter(seed_compare.spawn(10_000))

    # 1. Data and model inputs (lecture 08)
    teams, world_cup_history = build_processed_data(params)
    ratings = np.array([rating for _, rating in teams])
    target = choose_target(teams, params["tournament"]["target"])
    P = probability_matrix(ratings)

    # 2. Known reference (lecture 06)
    exact = exact_win_probabilities(P)
    write_csv(
        output / "exact_probabilities.csv",
        [{"team": n, "elo": r, "exact_win_probability": float(p)} for (n, r), p in zip(teams, exact)],
    )
    exact_target = float(exact[target])

    # 3. Pilot and budget planning (lecture 07)
    sim = params["simulation"]
    q = sim["is_target_win_prob"]
    rng_naive, rng_is = (np.random.default_rng(s) for s in seed_pilot.spawn(2))
    pilot_rows = []
    for method, values in (
        ("naive", simulate_naive(P, target, sim["pilot_n"], rng_naive)),
        ("importance", simulate_importance(P, target, sim["pilot_n"], rng_is, q)),
    ):
        s = summarize(values)
        target_se = sim["target_relative_se"] * s["estimate"] if s["estimate"] > 0 else 0
        pilot_rows.append(
            {
                "method": method,
                "pilot_n": s["n"],
                "estimate": s["estimate"],
                "se": s["se"],
                "ci_low": s["ci_low"],
                "ci_high": s["ci_high"],
                "hits": s["hits"],
                "target_relative_se": sim["target_relative_se"],
                "required_n": required_n(s["n"], s["se"], target_se) if target_se > 0 else "inf",
            }
        )
    write_csv(output / "pilot_and_budget.csv", pilot_rows)

    # 4. Equal-budget comparison of the two estimators (lectures 05, 14)
    comparison = compare_estimators(
        P, target, exact_target, sim["budgets"], sim["replications"], q, compare_streams
    )
    write_csv(output / "estimator_comparison.csv", comparison)

    # 5. Input-model uncertainty (lecture 08) with quantiles (lecture 09)
    iu = params["input_uncertainty"]
    samples = input_uncertainty(
        ratings, target, np.random.default_rng(seed_inputs), iu["draws"],
        iu["elo_error_low"], iu["elo_error_mode"], iu["elo_error_high"],
    )
    write_csv(
        output / "input_uncertainty.csv",
        [{
            "draws": iu["draws"],
            "p10": float(np.quantile(samples, 0.10)),
            "median": float(np.quantile(samples, 0.50)),
            "p90": float(np.quantile(samples, 0.90)),
            "exact_with_point_ratings": exact_target,
        }],
    )

    # 6. Validation of the Elo model with the bootstrap (lecture 09)
    val = params["validation"]
    expected, actual = favourite_scores(world_cup_history, val["first_year"], val["last_year"])
    boot = bootstrap_mean_difference(expected, actual, np.random.default_rng(seed_boot), val["bootstrap_resamples"])
    write_csv(
        output / "elo_validation.csv",
        [{
            "matches": int(expected.size),
            "mean_expected_score_favourite": float(expected.mean()),
            "mean_actual_score_favourite": float(actual.mean()),
            "difference": float((actual - expected).mean()),
            "bootstrap_p2_5": float(np.quantile(boot, 0.025)),
            "bootstrap_p97_5": float(np.quantile(boot, 0.975)),
            "resamples": val["bootstrap_resamples"],
        }],
    )
    table = calibration_table(expected, actual, [0.5, 0.6, 0.7, 0.8, 0.9, 1.0001])
    write_csv(output / "elo_calibration.csv", table)

    # 7. Figures
    plots.plot_exact_probabilities(teams, exact, target, output / "figures" / "exact_probabilities.png")
    plots.plot_estimator_comparison(comparison, exact_target, output / "figures" / "estimator_comparison.png")
    plots.plot_input_uncertainty(samples, exact_target, output / "figures" / "input_uncertainty.png")
    plots.plot_calibration(table, output / "figures" / "elo_calibration.png")

    # 8. Result file with its origin (lecture 19, optional part)
    result = {
        "target_team": teams[target][0],
        "target_elo": float(ratings[target]),
        "exact_win_probability": exact_target,
        "pilot": pilot_rows,
        "metadata": run_metadata(params, args.output),
    }
    with open(output / "ergebnis.json", "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, default=str)

    print(f"Underdog: {teams[target][0]} (Elo {ratings[target]:.0f})")
    print(f"Exact probability to win the tournament: {exact_target:.6f}")
    for row in comparison:
        print(
            f"{row['method']:>10}  N={row['budget']:>6}  mean={row['mean_estimate']:.6f}  "
            f"sd={row['sd_of_estimates']:.2e}  zero-hit runs={row['share_runs_with_zero_hits']:.0%}"
        )
    print(f"Results written to {output}")


if __name__ == "__main__":
    main()
