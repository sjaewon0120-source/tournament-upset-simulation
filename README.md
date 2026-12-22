# Rare Upset Runs in a Single-Elimination Tournament

**Question.** How likely is it that the weakest of the 16 teams in the round of 16
of the FIFA World Cup 2026 wins the whole tournament, and how much better does
importance sampling estimate this rare probability than naive Monte Carlo
with the same budget?

Simulation Tools project, TH Nürnberg, winter semester 2026/27.
Team: Jaewon Suh, Blagoja Mitrev.

## Reproduce

Python 3.12 or newer. From an empty folder:

```bash
git clone https://github.com/sjaewon0120-source/tournament-upset-simulation.git
cd tournament-upset-simulation
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m upsetsim
```

Expected: `30 passed`, then the run (about 20 seconds) prints the
underdog and writes every table and figure to `reports/`.
To check that you get the same numbers, write to a second folder and compare:

```bash
.venv/bin/python -m upsetsim --output reports/probe
diff reports/estimator_comparison.csv reports/probe/estimator_comparison.csv
```

`diff` should print nothing (same seed, same packages, same `parameter.toml`).

## Results (seed 20260704)

| Quantity | Value | File |
|---|---|---|
| Underdog (lowest Elo) | Egypt, Elo 1866 | `data/processed/elo_round_of_16.csv` |
| Exact probability that Egypt wins | 0.000995 (about 1 in 1,000) | `reports/exact_probabilities.csv` |
| Naive MC, N = 1,000: runs that estimate 0 | 31 of 100 | `reports/estimator_comparison.csv` |
| SD of estimates, N = 10,000: naive / importance | 3.1e-4 / 4.5e-5 | `reports/estimator_comparison.csv` |
| Budget for 5% relative SE: naive / importance | 444,089 / 8,458 tournaments | `reports/pilot_and_budget.csv` |
| Input uncertainty (Elo ± 50, triangular): P10 to P90 | 0.00056 to 0.00164 | `reports/input_uncertainty.csv` |
| Elo calibration on 448 World Cup matches 1998–2022 | actual − expected = +0.007, 95% bootstrap [−0.031, 0.043] | `reports/elo_validation.csv` |

Figures are in `reports/figures/`. `reports/ergebnis.json` stores the
parameters, seed, Python and package versions and a checksum of the model code.

## Model and limits

* **Win probability.** Elo ratings are computed by us from all international
  matches before 4 July 2026, with the method of the World Football Elo Ratings
  (eloratings.net): K by match importance, goal-difference factor, +100 for the
  home team, penalty shoot-outs count as draws.
  The probability that team *i* beats team *j* is
  `P = 1 / (1 + 10^(-(R_i - R_j)/400))`.
* **Knockout matches.** A knockout match always has a winner. If extra time and
  penalties are a coin flip, the chance to advance is P(win) + ½·P(draw), which
  is exactly the Elo expected score. All matches are treated as neutral venues.
* **Independence.** Matches are independent, ratings do not change during the
  tournament, no injuries or form effects.
* **What does not follow.** A small standard error only measures simulation
  noise for these fixed inputs. It says nothing about whether Elo is the right
  model (see input uncertainty and calibration).

## Methods (course chapters)

| Chapter | Where |
|---|---|
| 01 Environment | `requirements.txt`, `.venv`, notebook runs top to bottom |
| 02 Functions and tests | `upsetsim/`, `tests/` |
| 03 Seed | `parameter.toml`, independent streams via `SeedSequence.spawn` |
| 04 Hit rate | `simulate_naive` (1 if the underdog wins, else 0) |
| 05 SE and intervals | `estimators.summarize`, 100 replications per budget |
| 06 Known reference | `exact_win_probabilities` (exact bracket recursion) |
| 07 Budget | `estimators.required_n` from a pilot run |
| 08 Input model | Elo inputs with source, triangular rating error (`inputs.py`) |
| 09 Quantiles and bootstrap | P10/P90 of input uncertainty, bootstrap of Elo calibration (`validation.py`) |
| 14 Rare events, weights | `simulate_importance`, effective sample size |

## Where is what

```
README.md            this file
requirements.txt     pinned packages (==)
pyproject.toml       package and pytest settings
parameter.toml       seed and all assumptions, single source
data/raw/            downloaded data, read only (see data/raw/SOURCE.md)
data/processed/      Elo ratings, written by the run
notebooks/           explanation, imports the package
upsetsim/            model code: elo, tournament, estimators, inputs, validation
tests/               pytest with hand-calculated cases
reports/             tables and ergebnis.json, written by the run
reports/figures/     figures, written by the run
```
