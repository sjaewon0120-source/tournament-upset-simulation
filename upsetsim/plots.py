"""Figures for the report and the slides. Only written by a run."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def plot_exact_probabilities(teams, exact, target, path):
    order = np.argsort(exact)[::-1]
    names = [teams[i][0] for i in order]
    values = exact[order] * 100
    colors = ["tab:red" if i == target else "tab:blue" for i in order]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(names[::-1], values[::-1], color=colors[::-1])
    ax.set_xlabel("Probability to win the tournament (%)")
    ax.set_title("Exact title probabilities from Elo ratings (round of 16)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_estimator_comparison(rows, exact_target, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method, marker in (("naive", "o"), ("importance", "s")):
        sub = [r for r in rows if r["method"] == method]
        budgets = [r["budget"] for r in sub]
        spread = [r["sd_of_estimates"] / exact_target for r in sub]
        ax.plot(budgets, spread, marker=marker, label=method)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Simulated tournaments per run (budget)")
    ax.set_ylabel("Relative scatter of the estimate (SD / exact)")
    ax.set_title("Same budget, different precision")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_input_uncertainty(samples, exact_target, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(samples * 100, bins=50, color="tab:gray")
    ax.axvline(exact_target * 100, color="tab:red", label="with the published-method ratings")
    ax.set_xlabel("Probability that the underdog wins (%)")
    ax.set_ylabel("Number of perturbed rating sets")
    ax.set_title("Uncertainty from the Elo inputs, not from simulation")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_calibration(table, path):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0.5, 1], [0.5, 1], "k--", label="perfect calibration")
    ax.plot([r["mean_expected"] for r in table], [r["mean_actual"] for r in table], "o-", label="World Cups")
    ax.set_xlabel("Expected score of the favourite (Elo)")
    ax.set_ylabel("Actual score of the favourite")
    ax.set_title("Is Elo calibrated?")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
