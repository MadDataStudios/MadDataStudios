"""Simulate a 128-player Slam draw many times.

Each match is decided by the exact best-of-5 Markov probability (identical in
distribution to playing every point - see test_model.py), so 20,000
tournaments take about a second.
"""
import numpy as np

import markov
from ratings import inv_logit, logit, SURF

ROUNDS = ["R128", "R64", "R32", "R16", "QF", "SF", "F", "W"]


def bracket_from_results(g):
    """Rebuild the draw order (128 slots) of a finished Slam from its results.

    Starts at the final and walks back down each player's path, so it does not
    depend on how the source numbers its matches.
    """
    order = ["R128", "R64", "R32", "R16", "QF", "SF", "F"]
    by_round = {r: g[g.rnd == r] for r in order}
    lookup = {}
    for r in order:
        for row in by_round[r].itertuples(index=False):
            lookup[(r, row.w_id)] = (row.w_id, row.l_id)
            lookup[(r, row.l_id)] = (row.w_id, row.l_id)

    def slots(pid, ridx):
        # all R128 slots in the section that `pid` won in round order[ridx]
        if ridx < 0:
            return [pid]
        a, b = lookup[(order[ridx], pid)]
        other = b if a == pid else a
        return slots(pid, ridx - 1) + slots(other, ridx - 1)

    fin = by_round["F"].iloc[0]
    out = slots(fin.w_id, 5) + slots(fin.l_id, 5)
    if len(out) != 128 or len(set(out)) != 128:
        raise ValueError("bracket rebuild failed")
    return out


def prob_matrix(snap, players, model, surface, final, w_blend=0.5, c2=1.0, c3=1.0):
    """P[i, j] = P(player i beats player j) in a best-of-5 Slam match."""
    surface = SURF.get(surface, "hard")
    s = [snap[p] for p in players]
    elo = np.array([0.5 * v["elo"] + 0.5 * v["elo_s"] for v in s])
    x = np.array([0.5 * v["x"] + 0.5 * v["x_s"] for v in s])
    p1 = 1 / (1 + 10 ** (-(elo[:, None] - elo[None, :]) / 400))
    if model == "M1":
        return p1
    d2 = markov.edge_from_match_prob(p1, surface, 3, "tb7")
    p2 = markov.match_prob_from_edge(c2 * d2, surface, 5, final)
    if model == "M2":
        return p2
    p3 = markov.match_prob_from_edge(c3 * (x[:, None] - x[None, :]), surface, 5, final)
    if model == "M3":
        return p3
    return inv_logit(w_blend * logit(p2) + (1 - w_blend) * logit(p3))


def simulate(P, n_sims=20000, seed=0, absent=None, hazard=None):
    """P: (128,128) matrix in bracket order. Returns reach[k, r] = P(player k reaches round r).

    absent: optional array of per-player probabilities of NOT showing up (they
    lose their first match by walkover in that share of simulations).
    """
    rng = np.random.default_rng(seed)
    n = P.shape[0]
    alive = np.tile(np.arange(n), (n_sims, 1))
    reach = np.zeros((n, len(ROUNDS)))
    reach[:, 0] = 1.0
    out_mask = None
    if absent is not None:
        out_mask = rng.random((n_sims, n)) < np.asarray(absent)[None, :]
        reach[:, 0] = 1 - np.asarray(absent)
    r = 0
    while alive.shape[1] > 1:
        a, b = alive[:, 0::2], alive[:, 1::2]
        p = P[a, b]
        if r == 0 and out_mask is not None:
            oa = np.take_along_axis(out_mask, a, 1)
            ob = np.take_along_axis(out_mask, b, 1)
            p = np.where(oa & ~ob, 0.0, np.where(ob & ~oa, 1.0, p))
        if hazard is not None:  # in-tournament withdrawal / retirement before or during the match
            hz = np.asarray(hazard)
            ra = rng.random(p.shape) < hz[a]
            rb = rng.random(p.shape) < hz[b]
            p = np.where(ra & ~rb, 0.0, np.where(rb & ~ra, 1.0, p))
        win_a = rng.random(p.shape) < p
        alive = np.where(win_a, a, b)
        r += 1
        reach[:, r] = np.bincount(alive.ravel(), minlength=n) / n_sims
    return reach


def seeded_random_draw(players_ranked, rng):
    """Random 128 draw following Slam seeding rules (32 seeds).

    players_ranked: list of 128 ids, best first (seed 1..32 = first 32).
    Seeds 1/2 opposite halves; 3-4 the other quarters; 5-8 the other eighths;
    9-16 and 17-32 drawn into their sixteenth/thirty-second sections; the rest random.
    """
    n = 128
    slots = [None] * n
    seeds = players_ranked[:32]
    others = list(players_ranked[32:])
    # seed lines (standard positions, 0-indexed)
    s1, s2 = 0, 127
    q = [32, 95]          # tops/bottoms of the other quarters
    e = [31, 63, 64, 96]  # other eighths
    sixteenth = [15, 16, 47, 48, 79, 80, 111, 112]
    t32 = [7, 8, 23, 24, 39, 40, 55, 56, 71, 72, 87, 88, 103, 104, 119, 120]
    slots[s1], slots[s2] = seeds[0], seeds[1]
    for group, lines in ((seeds[2:4], q), (seeds[4:8], e), (seeds[8:16], sixteenth), (seeds[16:32], t32)):
        lines = list(lines)
        rng.shuffle(lines)
        for pid, ln in zip(group, lines):
            slots[ln] = pid
    rng.shuffle(others)
    it = iter(others)
    for i in range(n):
        if slots[i] is None:
            slots[i] = next(it)
    return slots
