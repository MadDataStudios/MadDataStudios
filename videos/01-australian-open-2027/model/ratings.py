"""Three rating models, run match by match in date order (no peeking ahead).

M1 "Elo"        : classic surface-blended Elo on wins and losses (the baseline
                  everyone uses). Its probabilities are really best-of-3 numbers.
M2 "Elo + BO5"  : M1, but the Elo probability is turned into a point-level edge
                  and replayed through the exact Markov chain at the real match
                  format (best of 5, Slam final-set rule).
M3 "Point edge" : a rating measured in *points*: each match, the share of games
                  won is converted to the point edge that explains it, and the
                  rating moves toward it. Uses margin, not just W/L.
M4 "Blend"      : logit-average of M2 and M3 (weight fitted on 2005-2012 only).
"""
import math
from collections import defaultdict

import numpy as np

import markov

SURF = {"hard": "hard", "carpet": "hard", "clay": "clay", "grass": "grass"}

DEFAULTS = dict(elo_slam_mult=1.1, surf_w=0.5, kmin=0.03, n0=12, start_edge=-0.02,
                gs_clip=0.35)


def elo_k(n):
    return 250.0 / (n + 5) ** 0.4


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def inv_logit(x):
    return 1 / (1 + np.exp(-x))


class Ratings:
    def __init__(self, **params):
        self.p = dict(DEFAULTS, **params)
        self.elo = defaultdict(lambda: 1500.0)
        self.elo_s = defaultdict(lambda: 1500.0)
        self.n = defaultdict(int)
        self.n_s = defaultdict(int)
        self.x = defaultdict(lambda: self.p["start_edge"])
        self.x_s = defaultdict(lambda: self.p["start_edge"])
        self.m_n = defaultdict(int)
        self.m_ns = defaultdict(int)
        self.last = {}

    # ---- predictions ----
    def elo_diff(self, a, b, surf):
        w = self.p["surf_w"]
        return (1 - w) * (self.elo[a] - self.elo[b]) + w * (self.elo_s[(a, surf)] - self.elo_s[(b, surf)])

    def p_elo(self, a, b, surf):
        return 1 / (1 + 10 ** (-self.elo_diff(a, b, surf) / 400))

    def edge(self, a, b, surf):
        w = self.p["surf_w"]
        return (1 - w) * (self.x[a] - self.x[b]) + w * (self.x_s[(a, surf)] - self.x_s[(b, surf)])

    def predict(self, a, b, surf, best_of=3, final="tb7", w_blend=0.5):
        surf = SURF.get(surf, "hard")
        p1 = self.p_elo(a, b, surf)
        d2 = markov.edge_from_match_prob(p1, surf, 3, "tb7")
        p2 = float(markov.match_prob_from_edge(d2, surf, best_of, final))
        p3 = float(markov.match_prob_from_edge(self.edge(a, b, surf), surf, best_of, final))
        p4 = float(inv_logit(w_blend * logit(p2) + (1 - w_blend) * logit(p3)))
        return p1, p2, p3, p4, float(d2), float(self.edge(a, b, surf))

    # ---- updates ----
    def update(self, w, l, surf, level, status, w_games, l_games, date):
        surf = SURF.get(surf, "hard")
        if status == "wo":
            return
        mult = self.p["elo_slam_mult"] if level == "G" else 1.0
        pe = self.p_elo(w, l, surf)
        pe_s = 1 / (1 + 10 ** (-(self.elo_s[(w, surf)] - self.elo_s[(l, surf)]) / 400))
        pe_o = 1 / (1 + 10 ** (-(self.elo[w] - self.elo[l]) / 400))
        self.elo[w] += mult * elo_k(self.n[w]) * (1 - pe_o)
        self.elo[l] -= mult * elo_k(self.n[l]) * (1 - pe_o)
        self.elo_s[(w, surf)] += mult * elo_k(self.n_s[(w, surf)]) * (1 - pe_s)
        self.elo_s[(l, surf)] -= mult * elo_k(self.n_s[(l, surf)]) * (1 - pe_s)
        self.n[w] += 1; self.n[l] += 1
        self.n_s[(w, surf)] += 1; self.n_s[(l, surf)] += 1
        self.last[w] = date; self.last[l] = date
        if status != "ok" or (w_games + l_games) < 12:
            return
        gs = w_games / (w_games + l_games)
        d_obs = float(np.clip(markov.edge_from_game_share(gs, surf), -self.p["gs_clip"], self.p["gs_clip"]))
        kmin, n0 = self.p["kmin"], self.p["n0"]
        # overall
        err = d_obs - (self.x[w] - self.x[l])
        self.x[w] += max(kmin, 1 / (self.m_n[w] + n0)) * err
        self.x[l] -= max(kmin, 1 / (self.m_n[l] + n0)) * err
        # surface
        err_s = d_obs - (self.x_s[(w, surf)] - self.x_s[(l, surf)])
        self.x_s[(w, surf)] += max(kmin, 1 / (self.m_ns[(w, surf)] + n0)) * err_s
        self.x_s[(l, surf)] -= max(kmin, 1 / (self.m_ns[(l, surf)] + n0)) * err_s
        self.m_n[w] += 1; self.m_n[l] += 1
        self.m_ns[(w, surf)] += 1; self.m_ns[(l, surf)] += 1

    def snapshot(self, players, surf):
        surf = SURF.get(surf, "hard")
        return {pid: dict(elo=self.elo[pid], elo_s=self.elo_s[(pid, surf)], n=self.n[pid],
                          x=self.x[pid], x_s=self.x_s[(pid, surf)]) for pid in players}


def run(df, params=None, w_blend=0.5, snapshot_slams=True):
    """Walk through every match in date order.

    Returns (preds, snaps, R):
      preds - list of dicts with pre-match predictions for Slam main-draw matches
      snaps - {tid: {"players": snapshot, "surface":..., "slug":..., "year":...}}
              taken just before each Slam's first main-draw match
      R     - the final Ratings object
    """
    R = Ratings(**(params or {}))
    preds, snaps = [], {}
    slam_md = df[(df.level == "G") & (df.rnd != "Q")]
    slam_players = {tid: set(g.w_id) | set(g.l_id) for tid, g in slam_md.groupby("tid")}
    cols = ["date", "tid", "slug", "level", "surface", "rnd", "best_of", "w_id", "l_id",
            "status", "w_games", "l_games", "year"]
    for row in df[cols].itertuples(index=False):
        is_slam_md = row.level == "G" and row.rnd != "Q"
        if is_slam_md and snapshot_slams and row.tid not in snaps:
            snaps[row.tid] = {"players": R.snapshot(slam_players[row.tid], row.surface),
                              "surface": SURF.get(row.surface, "hard"), "slug": row.slug,
                              "year": row.year}
        if is_slam_md and row.status != "wo":
            final = markov.slam_final_set_rule(row.slug, row.year)
            p1, p2, p3, p4, d2, d3 = R.predict(row.w_id, row.l_id, row.surface, 5, final, w_blend)
            preds.append(dict(tid=row.tid, year=row.year, slug=row.slug, rnd=row.rnd,
                              surface=SURF.get(row.surface, "hard"), final=final,
                              w_id=row.w_id, l_id=row.l_id, M1=p1, M2=p2, M3=p3, M4=p4, d2=d2, d3=d3))
        R.update(row.w_id, row.l_id, row.surface, row.level, row.status,
                 row.w_games, row.l_games, row.date)
    return preds, snaps, R
