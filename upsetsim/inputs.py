"""Input-model uncertainty (lecture 08).

More Monte Carlo runs make the estimate more precise for *fixed* inputs.
They do not make the Elo ratings correct. Here we perturb every rating
with a triangular error and recompute the exact probability, so the
spread we see comes only from the inputs, not from simulation noise.
"""

import numpy as np

from .tournament import exact_win_probabilities, probability_matrix


def perturb_ratings(ratings, rng, low, mode, high):
    """Add an independent triangular error to every rating."""
    ratings = np.asarray(ratings, dtype=float)
    return ratings + rng.triangular(low, mode, high, size=ratings.shape)


def input_uncertainty(ratings, target, rng, draws, low, mode, high):
    """Exact target win probability under `draws` perturbed rating sets."""
    results = np.empty(draws)
    for k in range(draws):
        P = probability_matrix(perturb_ratings(ratings, rng, low, mode, high))
        results[k] = exact_win_probabilities(P)[target]
    return results
