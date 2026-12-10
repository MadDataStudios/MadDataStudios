"""Model bake-off: is the current blend (M4) the best way to predict Slam matches?

Same rules as backtest.py: everything is computed from data before each match;
models are fitted on 2005-2012 and scored on 2013-2022 Slam main-draw matches.

Candidates
  M1  Elo (standard, best-of-3 probabilities)
  M4  current final model (Elo + point-edge blend through best-of-5 Markov)
  G   Glicko (rating + uncertainty RD that grows during layoffs) -> BO5 Markov
  LR  logistic regression on ~20 pre-match features
  GBM LightGBM on the same features (trained on all tour matches 2005-12)
  STK stacked: logistic regression on the model probabilities + form/fatigue/rust/H2H
Run:  python3 model_zoo.py   -> output/model_zoo_report.md
"""
import json
import math
import os
import zlib
from collections import defaultdict, deque

import numpy as np
import pandas as pd

import markov
import slam_sim
from load_data import load_all
from ratings import Ratings, SURF, logit, inv_logit

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
TUNE, TEST = range(2005, 2013), range(2013, 2023)
Q = math.log(10) / 400


class Glicko:
    def __init__(self, c=10.0, rd0=300.0):
        self.r = defaultdict(lambda: 1500.0)
        self.rd = defaultdict(lambda: rd0)
        self.last = {}
        self.c, self.rd0 = c, rd0

    def _rd_now(self, p, date):
        rd = self.rd[p]
        if p in self.last:
            t = max((date - self.last[p]).days, 0)
            rd = min(math.sqrt(rd * rd + self.c * self.c * t), 350.0)
        return rd

    @staticmethod
    def g(rd):
        return 1 / math.sqrt(1 + 3 * Q * Q * rd * rd / math.pi ** 2)

    def prob(self, a, b, date):
        ra, rb = self.r[a], self.r[b]
        rda, rdb = self._rd_now(a, date), self._rd_now(b, date)
        return 1 / (1 + 10 ** (-self.g(math.sqrt(rda * rda + rdb * rdb)) * (ra - rb) / 400)), rda, rdb

    def update(self, w, l, date):
        rdw, rdl = self._rd_now(w, date), self._rd_now(l, date)
        rw, rl = self.r[w], self.r[l]
        for p, r, rd, ro, rdo, s in ((w, rw, rdw, rl, rdl, 1.0), (l, rl, rdl, rw, rdw, 0.0)):
            gg = self.g(rdo)
            e = 1 / (1 + 10 ** (-gg * (r - ro) / 400))
            d2 = 1 / (Q * Q * gg * gg * e * (1 - e))
            denom = 1 / (rd * rd) + 1 / d2
            self.r[p] = r + Q / denom * gg * (s - e)
            self.rd[p] = max(math.sqrt(1 / denom), 30.0)
            self.last[p] = date


FEATS = ["elo_diff", "elo_s_diff", "l_m2", "edge_diff", "l_m3", "l_glicko", "rd_a", "rd_b",
         "logn_a", "logn_b", "form10_diff", "form52_diff", "rust_a", "rust_b",
         "games_in_event_a", "games_in_event_b", "matches14_a", "matches14_b", "h2h",
         "best_of5", "grass", "clay", "rnd_order"]


def build(df, params, c2, c3, wb):
    """One pass in date order: pre-match features for every match + snapshots for Slams."""
    R = Ratings(**params)
    G = Glicko()
    hist = defaultdict(lambda: deque(maxlen=60))   # (date, won)
    h2h = defaultdict(int)
    event_games = defaultdict(int)                 # (tid, pid) -> games played so far
    rng = np.random.default_rng(7)
    rows, snaps = [], {}
    slam_md = df[(df.level == "G") & (df.rnd != "Q")]
    slam_players = {t: set(g.w_id) | set(g.l_id) for t, g in slam_md.groupby("tid")}

    def pfeat(p, date):
        h = hist[p]
        last10 = [x[1] for x in list(h)[-10:]]
        yr = [x[1] for x in h if (date - x[0]).days <= 365]
        f10 = (sum(last10) + 2.5) / (len(last10) + 5)
        f52 = (sum(yr) + 5) / (len(yr) + 10)
        rust = math.log1p((date - h[-1][0]).days) if h else math.log1p(365)
        m14 = sum(1 for x in h if (date - x[0]).days <= 14)
        return f10, f52, rust, m14

    cols = ["date", "tid", "slug", "level", "surface", "rnd", "rnd_order", "best_of", "w_id", "l_id",
            "status", "w_games", "l_games", "year"]
    for r in df[cols].itertuples(index=False):
        surf = SURF.get(r.surface, "hard")
        is_slam_md = r.level == "G" and r.rnd != "Q"
        if is_slam_md and r.tid not in snaps:
            pl = slam_players[r.tid]
            snaps[r.tid] = {"players": {p: dict(**R.snapshot([p], surf)[p], g_r=G.r[p],
                                                g_rd=G._rd_now(p, r.date), feat=pfeat(p, r.date)) for p in pl},
                            "h2h": {k: v for k, v in h2h.items() if k[0] in pl and k[1] in pl},
                            "surface": surf, "slug": r.slug, "year": r.year}
        if r.status != "wo" and r.year >= 2003:
            a, b = (r.w_id, r.l_id) if rng.random() < 0.5 else (r.l_id, r.w_id)
            final = markov.slam_final_set_rule(r.slug, r.year) if r.best_of == 5 else "tb7"
            p1, _, _, _, d2, d3 = R.predict(a, b, surf, r.best_of, final, wb)
            m2 = float(markov.match_prob_from_edge(c2 * d2, surf, r.best_of, final))
            m3 = float(markov.match_prob_from_edge(c3 * d3, surf, r.best_of, final))
            m4 = float(inv_logit(wb * logit(m2) + (1 - wb) * logit(m3)))
            pg, rda, rdb = G.prob(a, b, r.date)
            dg = markov.edge_from_match_prob(pg, surf, 3, "tb7")
            pg5 = float(markov.match_prob_from_edge(dg, surf, r.best_of, final))
            fa, fb = pfeat(a, r.date), pfeat(b, r.date)
            nh = h2h[(a, b)] + h2h[(b, a)]
            rows.append(dict(
                year=r.year, tid=r.tid, slam=is_slam_md, y=int(a == r.w_id), M1=p1, M4=m4, G=pg5,
                elo_diff=R.elo_diff(a, b, surf), elo_s_diff=R.elo_s[(a, surf)] - R.elo_s[(b, surf)],
                l_m2=float(logit(m2)), edge_diff=d3, l_m3=float(logit(m3)), l_glicko=float(logit(pg5)),
                rd_a=rda, rd_b=rdb, logn_a=math.log1p(R.n[a]), logn_b=math.log1p(R.n[b]),
                form10_diff=fa[0] - fb[0], form52_diff=fa[1] - fb[1], rust_a=fa[2], rust_b=fb[2],
                games_in_event_a=event_games[(r.tid, a)], games_in_event_b=event_games[(r.tid, b)],
                matches14_a=fa[3], matches14_b=fb[3], h2h=(h2h[(a, b)] - h2h[(b, a)]) / (nh + 4),
                best_of5=int(r.best_of == 5), grass=int(surf == "grass"), clay=int(surf == "clay"),
                rnd_order=r.rnd_order))
        # updates
        R.update(r.w_id, r.l_id, r.surface, r.level, r.status, r.w_games, r.l_games, r.date)
        if r.status != "wo":
            G.update(r.w_id, r.l_id, r.date)
            hist[r.w_id].append((r.date, 1)); hist[r.l_id].append((r.date, 0))
            h2h[(r.w_id, r.l_id)] += 1
            event_games[(r.tid, r.w_id)] += r.w_games + r.l_games
            event_games[(r.tid, r.l_id)] += r.w_games + r.l_games
    return pd.DataFrame(rows), snaps


def scores(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    fav = np.maximum(p, 1 - p)
    hit = np.where(p >= 0.5, y, 1 - y)
    bins = np.clip(((fav - 0.5) / 0.05).astype(int), 0, 9)
    ece = sum(abs(fav[bins == k].mean() - hit[bins == k].mean()) * (bins == k).mean() for k in range(10) if (bins == k).any())
    return dict(log_loss=float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()),
                brier=float(((p - y) ** 2).mean()), accuracy=float(((p >= 0.5) == (y == 1)).mean()), ece=float(ece))


def main():
    summ = json.load(open(os.path.join(OUT, "backtest_summary.json")))
    P = summ["params"]
    params, c2, c3, wb = dict(kmin=P["kmin"], n0=P["n0"]), P["c2"], P["c3"], summ["blend_weight_M2"]
    df = load_all()
    df = df[df.date.dt.year <= 2022]
    X, snaps = build(df, params, c2, c3, wb)
    print(f"{len(X):,} matches with features")

    # Glicko: shrink factor like the others, fitted on the tuning Slams
    tune_s = X[X.slam & X.year.isin(TUNE)]
    test_s = X[X.slam & X.year.isin(TEST)]

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    import lightgbm as lgb

    train_all = X[X.year.isin(TUNE)]
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
    lr.fit(train_all[FEATS], train_all.y)
    gbm = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=80,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1)
    gbm.fit(train_all[FEATS], train_all.y)
    # stacker: fitted on Slam matches only (the format we care about)
    SF = ["l_m2", "l_m3", "l_glicko", "form10_diff", "form52_diff", "rust_a", "rust_b",
          "games_in_event_a", "games_in_event_b", "h2h"]
    stk = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
    stk.fit(tune_s[SF], tune_s.y)

    preds = {"M1 Elo (standard)": test_s.M1.values, "M4 current blend": test_s.M4.values,
             "Glicko + BO5": test_s.G.values,
             "Logistic regression (23 features)": lr.predict_proba(test_s[FEATS])[:, 1],
             "LightGBM (23 features)": gbm.predict_proba(test_s[FEATS])[:, 1],
             "Stacked ensemble": stk.predict_proba(test_s[SF])[:, 1]}
    preds["Average of M4 + Glicko + LightGBM"] = inv_logit((logit(preds["M4 current blend"]) + logit(preds["Glicko + BO5"]) + logit(preds["LightGBM (23 features)"])) / 3)
    y = test_s.y.values
    res = {k: scores(y, v) for k, v in preds.items()}

    # bootstrap each vs M4, resampling Slams
    tids = test_s.tid.values
    uniq = np.unique(tids)
    idx = {t: np.where(tids == t)[0] for t in uniq}
    rng = np.random.default_rng(0)
    def ll(p, ix):
        p = np.clip(p[ix], 1e-6, 1 - 1e-6); yy = y[ix]
        return -(yy * np.log(p) + (1 - yy) * np.log(1 - p)).mean()
    samples = [np.concatenate([idx[t] for t in rng.choice(uniq, len(uniq))]) for _ in range(2000)]
    base = preds["M4 current blend"]
    for k, v in preds.items():
        res[k]["beats_M4_share"] = float(np.mean([ll(v, s) < ll(base, s) for s in samples])) if k != "M4 current blend" else None

    # what the GBM leans on
    imp = pd.Series(gbm.booster_.feature_importance("gain"), index=FEATS).sort_values(ascending=False)
    lr_coef = pd.Series(lr[-1].coef_[0], index=FEATS).sort_values(key=abs, ascending=False)
    stk_coef = pd.Series(stk[-1].coef_[0], index=SF).sort_values(key=abs, ascending=False)

    # tournament level: champion chance under Glicko and the stacker vs M4
    champ_rows = []
    md = df[(df.level == "G") & (df.rnd != "Q")]
    for tid, g in md.groupby("tid"):
        year = int(g.year.iloc[0])
        if year not in TEST:
            continue
        players = slam_sim.bracket_from_results(g)
        sn = snaps[tid]; S = sn["players"]; surf = sn["surface"]
        final = markov.slam_final_set_rule(sn["slug"], year)
        champ = players.index(g[g.rnd == "F"].iloc[0].w_id)
        Pm4 = slam_sim.prob_matrix(S, players, "M4", surf, final, wb, c2, c3)
        Pm2 = slam_sim.prob_matrix(S, players, "M2", surf, final, wb, c2, c3)
        Pm3 = slam_sim.prob_matrix(S, players, "M3", surf, final, wb, c2, c3)
        gr = np.array([S[p]["g_r"] for p in players]); grd = np.array([S[p]["g_rd"] for p in players])
        gg = 1 / np.sqrt(1 + 3 * Q * Q * (grd[:, None] ** 2 + grd[None, :] ** 2) / math.pi ** 2)
        pg = 1 / (1 + 10 ** (-gg * (gr[:, None] - gr[None, :]) / 400))
        Pg = markov.match_prob_from_edge(markov.edge_from_match_prob(pg, surf, 3, "tb7"), surf, 5, final)
        fe = np.array([S[p]["feat"] for p in players])
        h = np.zeros((128, 128))
        for (a, b), v in sn["h2h"].items():
            if a in players and b in players:
                h[players.index(a), players.index(b)] += v
        H = (h - h.T) / (h + h.T + 4)
        F = pd.DataFrame({"l_m2": logit(Pm2).ravel(), "l_m3": logit(Pm3).ravel(), "l_glicko": logit(Pg).ravel(),
                          "form10_diff": (fe[:, 0][:, None] - fe[:, 0][None, :]).ravel(),
                          "form52_diff": (fe[:, 1][:, None] - fe[:, 1][None, :]).ravel(),
                          "rust_a": np.repeat(fe[:, 2], 128), "rust_b": np.tile(fe[:, 2], 128),
                          "games_in_event_a": 0.0, "games_in_event_b": 0.0, "h2h": H.ravel()})
        Ps = stk.predict_proba(F[SF])[:, 1].reshape(128, 128)
        Ps = (Ps + (1 - Ps.T)) / 2   # make it exactly consistent: P[i,j] + P[j,i] = 1
        for name, M in (("M4 current blend", Pm4), ("Glicko + BO5", Pg), ("Stacked ensemble", Ps)):
            reach = slam_sim.simulate(M, 20000, seed=zlib.crc32(tid.encode()))
            w = reach[:, -1]
            champ_rows.append(dict(model=name, tid=tid, p=float(w[champ]), rank=int((w > w[champ]).sum()) + 1))
    C = pd.DataFrame(champ_rows)
    csum = C.groupby("model").agg(avg_p_champion=("p", "mean"), log_score=("p", lambda s: float(-np.log(s.clip(1e-4)).mean())),
                                  favourite_won=("rank", lambda s: int((s == 1).sum())), top3=("rank", lambda s: int((s <= 3).sum())))

    L = ["# Model bake-off (test set: 2013-2022 Slam matches, fitted on 2005-2012)", "",
         f"{len(test_s):,} test matches. Lower log loss / Brier / ECE = better. "
         "'Beats M4' = share of 2,000 resamples of whole Slams where the model has lower log loss than the current blend.", "",
         "| Model | Log loss | Brier | Accuracy | Calibration error (ECE) | Beats M4 |", "|---|---|---|---|---|---|"]
    for k, v in sorted(res.items(), key=lambda kv: kv[1]["log_loss"]):
        b = "-" if v["beats_M4_share"] is None else f"{v['beats_M4_share']:.0%}"
        L.append(f"| {k} | {v['log_loss']:.4f} | {v['brier']:.4f} | {v['accuracy']:.1%} | {v['ece']:.3f} | {b} |")
    L += ["", "## Picking champions (39 Slams, 20,000 sims each)", "", "| Model | Avg. chance to champion | Log score | Favourite won | Champion in top 3 |", "|---|---|---|---|---|"]
    for k, r in csum.sort_values("log_score").iterrows():
        L.append(f"| {k} | {r.avg_p_champion:.1%} | {r.log_score:.3f} | {r.favourite_won} | {r.top3} |")
    L += ["", "## What the models lean on", "", "LightGBM gain importance (top 10): " + ", ".join(f"{k} {v/imp.sum():.0%}" for k, v in imp.head(10).items()),
          "", "Logistic regression standardised coefficients (top 10): " + ", ".join(f"{k} {v:+.2f}" for k, v in lr_coef.head(10).items()),
          "", "Stacker coefficients: " + ", ".join(f"{k} {v:+.2f}" for k, v in stk_coef.items())]
    open(os.path.join(OUT, "model_zoo_report.md"), "w").write("\n".join(L) + "\n")
    json.dump(dict(match=res, champions=csum.reset_index().to_dict("records")), open(os.path.join(OUT, "model_zoo_summary.json"), "w"), indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
