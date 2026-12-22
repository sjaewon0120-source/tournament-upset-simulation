"""Single-elimination tournament: exact probabilities and simulation.

Teams are given in bracket order: positions 0 and 1 meet in round 1,
the winner meets the winner of positions 2 and 3, and so on.
P[i, j] is the probability that team i beats team j in one match.
"""

import numpy as np

from .elo import expected_score


def probability_matrix(ratings):
    """P[i, j] = Elo expected score of i against j on neutral ground.

    In a knockout match a draw is decided by extra time or penalties.
    If penalties are a coin flip, the chance to advance is
    P(win) + 0.5 * P(draw), which is exactly the Elo expected score.
    """
    ratings = np.asarray(ratings, dtype=float)
    return expected_score(ratings[:, None], ratings[None, :])


def check_bracket_size(n_teams):
    rounds = int(np.log2(n_teams))
    if 2**rounds != n_teams:
        raise ValueError("number of teams must be a power of two")
    return rounds


def exact_win_probabilities(P):
    """Exact probability that each team wins the tournament.

    Works round by round: the chance to win a block of the bracket is
    the chance to win your half of the block times the chance to beat
    whoever comes out of the other half.
    """
    n_teams = P.shape[0]
    rounds = check_bracket_size(n_teams)
    reach = np.ones(n_teams)  # probability to have won all matches so far
    for r in range(rounds):
        block = 2 ** (r + 1)
        half = block // 2
        new_reach = np.zeros(n_teams)
        for start in range(0, n_teams, block):
            left = range(start, start + half)
            right = range(start + half, start + block)
            for i in left:
                new_reach[i] = reach[i] * sum(reach[j] * P[i, j] for j in right)
            for j in right:
                new_reach[j] = reach[j] * sum(reach[i] * P[j, i] for i in left)
        reach = new_reach
    return reach


def simulate_naive(P, target, n_runs, rng):
    """Naive Monte Carlo: one value per tournament, 1 if `target` wins else 0."""
    return simulate_importance(P, target, n_runs, rng, target_win_prob=None)


def simulate_importance(P, target, n_runs, rng, target_win_prob=0.5):
    """Importance sampling for the rare event "target wins the tournament".

    In every match of the target we draw from a changed model q in which
    the target wins with probability max(p, target_win_prob) instead of p.
    All other matches keep their real probabilities.
    Each tournament gets the weight prod(p / q) over the target's matches
    (likelihood ratio, lecture 14); its value is weight * 1{target wins}.
    With target_win_prob=None every weight is 1 (naive Monte Carlo).
    """
    n_teams = P.shape[0]
    check_bracket_size(n_teams)
    alive = np.tile(np.arange(n_teams), (n_runs, 1))
    weight = np.ones(n_runs)

    while alive.shape[1] > 1:
        a = alive[:, 0::2]
        b = alive[:, 1::2]
        p_a = P[a, b]
        u = rng.random(a.shape)
        a_wins = u < p_a

        if target_win_prob is not None:
            target_plays = (a == target) | (b == target)
            p_target = np.where(a == target, p_a, 1.0 - p_a)
            q_target = np.maximum(p_target, target_win_prob)
            target_wins = u < q_target
            a_wins = np.where(target_plays, (a == target) == target_wins, a_wins)
            ratio = np.where(target_wins, p_target / q_target, (1 - p_target) / (1 - q_target))
            weight *= np.prod(np.where(target_plays, ratio, 1.0), axis=1)

        alive = np.where(a_wins, a, b)

    return weight * (alive[:, 0] == target)
