"""Prove the model works: replay every men's Slam 2005-2022 using only data
from before each tournament, then score the forecasts.

Honest split: settings are tuned on 2005-2012 Slams only; 2013-2022 is the
untouched test set. Run:  python3 backtest.py
Outputs go to output/.
"""
import itertools
import zlib
import json
import os
import time

import numpy as np
import pandas as pd

import markov
import slam_sim
from load_data import load_all
from ratings import logit, inv_logit, run

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)
TUNE = range(2005, 2013)
TEST = range(2013, 2023)
MODELS = ["M1", "M2", "M3", "M4"]
NAMES = {"M1": "Elo (standard)", "M2": "Elo + best-of-5 Markov", "M3": "Point-edge rating",
         "M4": "Blend (final model)"}


def scaled(sub, dcol, c):
    """Re-price matches with the rating edge multiplied by c (c<1 = shrink)."""
    out = np.empty(len(sub))
    for (sf, fn), idx in sub.groupby(["surface", "final"]).indices.items():
        out[idx] = markov.match_prob_from_edge(c * sub[dcol].values[idx], sf, 5, fn)
    return out


CS = np.round(np.arange(0.5, 1.21, 0.05), 2)


def ll(p):
    return float(-np.log(np.clip(p, 1e-6, 1)).mean())


def match_metrics(pr, cols):
    res = {}
    for c in cols:
        p = pr[c].clip(1e-6, 1 - 1e-6)
        res[c] = dict(n=len(pr), accuracy=float((p > 0.5).mean()),
                      log_loss=float(-np.log(p).mean()), brier=float(((1 - p) ** 2).mean()))
    return res


def main(n_sims=20000):
    t0 = time.time()
    df = load_all()
    df = df[df.date.dt.year <= 2022]
    print(f"{len(df):,} matches loaded ({time.time()-t0:.0f}s)")

    # ---------- 1. tune point-edge settings on 2005-2012 only ----------
    grid = list(itertools.product([0.03, 0.045, 0.06, 0.08], [15, 30]))
    tune_rows = []
    for kmin, n0 in grid:
        preds, _, _ = run(df, dict(kmin=kmin, n0=n0), snapshot_slams=False)
        pr = pd.DataFrame(preds)
        pr = pr[pr.year.isin(TUNE)].reset_index(drop=True)
        best_ll = min(ll(scaled(pr, "d3", c)) for c in CS)
        tune_rows.append(dict(kmin=kmin, n0=n0, M3_logloss_2005_12=best_ll))
        print(f"  tune kmin={kmin} n0={n0}: M3 log loss {best_ll:.4f}")
    tune = pd.DataFrame(tune_rows).sort_values("M3_logloss_2005_12")
    best = tune.iloc[0]
    params = dict(kmin=float(best.kmin), n0=int(best.n0))

    preds, snaps, R = run(df, params)
    params = dict(params)
    pr = pd.DataFrame(preds)
    # shrink factors: real players vary day to day, so ratings overstate edges a little
    tr0 = pr[pr.year.isin(TUNE)].reset_index(drop=True)
    c2 = float(CS[int(np.argmin([ll(scaled(tr0, "d2", c)) for c in CS]))])
    c3 = float(CS[int(np.argmin([ll(scaled(tr0, "d3", c)) for c in CS]))])
    pr = pr.reset_index(drop=True)
    pr["M2"] = scaled(pr, "d2", c2)
    pr["M3"] = scaled(pr, "d3", c3)
    params.update(c2=c2, c3=c3)
    print(f"shrink factors: Elo edge x{c2}, point edge x{c3}")
    tr = pr[pr.year.isin(TUNE)]
    ws = np.linspace(0, 1, 21)
    lls = [float(-np.log(inv_logit(w * logit(tr.M2) + (1 - w) * logit(tr.M3)).clip(1e-6, 1)).mean()) for w in ws]
    w_blend = float(ws[int(np.argmin(lls))])
    pr["M4"] = inv_logit(w_blend * logit(pr.M2) + (1 - w_blend) * logit(pr.M3))
    print(f"chosen: {params}, blend weight on Elo side = {w_blend:.2f}")

    # ---------- 2. match-level scores ----------
    m_test = match_metrics(pr[pr.year.isin(TEST)], MODELS)
    # bootstrap over Slams: is the final model really better than plain Elo?
    te_ = pr[pr.year.isin(TEST)]
    per = te_.assign(d=-np.log(te_.M4) + np.log(te_.M1)).groupby("tid").d.agg(["sum", "size"])
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(5000):
        s_ = per.sample(len(per), replace=True, random_state=int(rng.integers(1 << 31)))
        boots.append(s_["sum"].sum() / s_["size"].sum())
    boots = np.array(boots)
    boot = dict(mean_logloss_diff_M4_minus_M1=float(per["sum"].sum() / per["size"].sum()),
                ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                share_of_resamples_M4_better=float((boots < 0).mean()))
    print("bootstrap", boot)
    m_all = match_metrics(pr[pr.year >= 2005], MODELS)

    # calibration (favourite's view), test period, final model
    te = pr[pr.year.isin(TEST)].copy()
    fav = np.maximum(te.M4, 1 - te.M4)
    fav_won = te.M4 >= 0.5
    bins = np.arange(0.5, 1.0001, 0.05)
    te["bin"] = pd.cut(fav, bins, include_lowest=True)
    calib = te.assign(fav=fav, fav_won=fav_won).groupby("bin", observed=True).agg(
        matches=("fav", "size"), predicted=("fav", "mean"), actual=("fav_won", "mean")).reset_index()
    calib["bin"] = calib["bin"].astype(str)

    # ---------- 3. full tournament simulations ----------
    slam_md = df[(df.level == "G") & (df.rnd != "Q")]
    names = pd.concat([df[["w_id", "w_name"]].set_axis(["id", "name"], axis=1),
                       df[["l_id", "l_name"]].set_axis(["id", "name"], axis=1)]).drop_duplicates("id")
    name_of = dict(zip(names.id, names.name))
    t_rows, reach_rows = [], []
    for tid, g in slam_md.groupby("tid"):
        year = int(g.year.iloc[0])
        if year < 2005:
            continue
        slug = g.slug.iloc[0]
        try:
            players = slam_sim.bracket_from_results(g)
        except Exception as e:  # noqa
            print("skip", tid, e)
            continue
        snap = snaps[tid]
        final = markov.slam_final_set_rule(slug, year)
        champ = g[g.rnd == "F"].iloc[0].w_id
        # how far each player actually got
        got = {p: "R128" for p in players}
        order = slam_sim.ROUNDS
        for row in g.itertuples(index=False):
            nxt = order[order.index(row.rnd) + 1]
            if order.index(nxt) > order.index(got[row.w_id]):
                got[row.w_id] = nxt
        for m in MODELS:
            P = slam_sim.prob_matrix(snap["players"], players, m, snap["surface"], final, w_blend, c2, c3)
            reach = slam_sim.simulate(P, n_sims, seed=zlib.crc32(tid.encode()))
            win_p = reach[:, -1]
            k = players.index(champ)
            rank = int((win_p > win_p[k]).sum()) + 1
            t_rows.append(dict(tid=tid, year=year, slug=slug, model=m, champion=name_of.get(champ),
                               p_champion=float(win_p[k]), champion_rank=rank,
                               favourite=name_of.get(players[int(np.argmax(win_p))]),
                               p_favourite=float(win_p.max())))
            for i, pid in enumerate(players):
                for r_i, r in enumerate(order[3:], start=3):  # R16 onwards
                    reach_rows.append(dict(tid=tid, year=year, model=m, player=name_of.get(pid),
                                           round=r, p=float(reach[i, r_i]),
                                           hit=int(order.index(got[pid]) >= r_i)))
        print(f"  {tid} {slug} {year}: champion {name_of.get(champ)}", flush=True)

    T = pd.DataFrame(t_rows)
    RR = pd.DataFrame(reach_rows)
    T.to_csv(os.path.join(OUT, "backtest_slams.csv"), index=False)
    RR[RR.model == "M4"].to_csv(os.path.join(OUT, "backtest_round_probs_final_model.csv"), index=False)
    pr.to_csv(os.path.join(OUT, "backtest_match_predictions.csv"), index=False)
    calib.to_csv(os.path.join(OUT, "calibration_matches_2013_2022.csv"), index=False)

    # tournament summary
    def tsum(sub):
        return dict(slams=len(sub), champion_was_favourite=int((sub.champion_rank == 1).sum()),
                    champion_in_top3=int((sub.champion_rank <= 3).sum()),
                    champion_in_top5=int((sub.champion_rank <= 5).sum()),
                    mean_p_champion=float(sub.p_champion.mean()),
                    champion_log_score=float(-np.log(sub.p_champion.clip(1e-4)).mean()))
    t_sum = {m: {"test_2013_22": tsum(T[(T.model == m) & T.year.isin(TEST)]),
                 "all_2005_22": tsum(T[(T.model == m)])} for m in MODELS}
    reach_brier = (RR[RR.year.isin(TEST)].assign(se=lambda d: (d.p - d.hit) ** 2)
                   .groupby(["model", "round"]).se.mean().unstack())
    # calibration of round-reach (QF and beyond), final model, test period
    rc = RR[(RR.model == "M4") & RR.year.isin(TEST) & RR["round"].isin(["QF", "SF", "F", "W"])].copy()
    rb = [0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0]
    rc["bin"] = pd.cut(rc.p, rb, include_lowest=True)
    rcal = rc.groupby("bin", observed=True).agg(n=("p", "size"), predicted=("p", "mean"),
                                                actual=("hit", "mean")).reset_index()
    rcal["bin"] = rcal["bin"].astype(str)
    rcal.to_csv(os.path.join(OUT, "calibration_round_reach_2013_2022.csv"), index=False)

    summary = dict(params=params, blend_weight_M2=w_blend, tuning=tune.to_dict("records"),
                   match_level_test=m_test, match_level_all=m_all, tournament=t_sum,
                   round_reach_brier_test=reach_brier.round(5).to_dict(), bootstrap=boot,
                   n_sims=n_sims)
    json.dump(summary, open(os.path.join(OUT, "backtest_summary.json"), "w"), indent=1, default=str)
    write_report(summary, T, calib, rcal)
    print(f"done in {time.time()-t0:.0f}s")


def write_report(s, T, calib, rcal):
    L = ["# Backtest: does the model actually work?", "",
         "Every men's Slam from 2005 to 2022 replayed with **only the data available the day before it started**. "
         "Settings were tuned on 2005-2012; **2013-2022 is untouched test data**. "
         "Data: ATP results via github.com/serve-and-volley/atp-world-tour-tennis-data (CC BY 4.0).", "",
         f"Chosen settings: {s['params']}, blend weight on the Elo side {s['blend_weight_M2']:.2f}.", "",
         "## 1. Picking the champion before the tournament (test set 2013-2022)", "",
         "| Model | Slams | Champion was the favourite | Champion in top 3 | Champion in top 5 | Avg. chance given to the eventual champion | Log score (lower = better) |",
         "|---|---|---|---|---|---|---|"]
    for m in MODELS:
        t = s["tournament"][m]["test_2013_22"]
        L.append(f"| {NAMES[m]} | {t['slams']} | {t['champion_was_favourite']} | {t['champion_in_top3']} | "
                 f"{t['champion_in_top5']} | {t['mean_p_champion']:.1%} | {t['champion_log_score']:.3f} |")
    L += ["", "Same table, all 2005-2022:", "", "| Model | Slams | Favourite won | Top 3 | Top 5 | Avg. chance to champion |", "|---|---|---|---|---|---|"]
    for m in MODELS:
        t = s["tournament"][m]["all_2005_22"]
        L.append(f"| {NAMES[m]} | {t['slams']} | {t['champion_was_favourite']} | {t['champion_in_top3']} | "
                 f"{t['champion_in_top5']} | {t['mean_p_champion']:.1%} |")
    L += ["", "## 2. Every Slam match (pre-match, test set 2013-2022)", "",
          "| Model | Matches | Accuracy | Log loss (lower = better) | Brier (lower = better) |", "|---|---|---|---|---|"]
    for m in MODELS:
        t = s["match_level_test"][m]
        L.append(f"| {NAMES[m]} | {t['n']:,} | {t['accuracy']:.1%} | {t['log_loss']:.4f} | {t['brier']:.4f} |")
    b = s["bootstrap"]
    L += ["", f"Is the final model really better than plain Elo? Resampling whole Slams 5,000 times, it has the lower "
          f"log loss in **{b['share_of_resamples_M4_better']:.0%}** of resamples (difference {b['mean_logloss_diff_M4_minus_M1']:+.4f}, "
          f"95% interval {b['ci95'][0]:+.4f} to {b['ci95'][1]:+.4f}). The gain per match is small; it shows up most when "
          "picking champions, because best-of-5 compounds edges over 7 rounds."]
    L += ["", "## 3. Calibration: when the model says 80%, does it happen 80% of the time?", "",
          "Matches (favourite's view, final model, 2013-2022):", "", "| Predicted band | Matches | Avg. predicted | Actually won |", "|---|---|---|---|"]
    for r in calib.itertuples(index=False):
        L.append(f"| {r.bin} | {r.matches} | {r.predicted:.1%} | {r.actual:.1%} |")
    L += ["", "Reaching the QF / SF / final / title (every player, every Slam, 2013-2022):", "",
          "| Predicted band | Cases | Avg. predicted | Actually happened |", "|---|---|---|---|"]
    for r in rcal.itertuples(index=False):
        L.append(f"| {r.bin} | {r.n} | {r.predicted:.1%} | {r.actual:.1%} |")
    L += ["", "## 4. Slam by slam (final model)", "", "| Slam | Champion | Model's chance | Champion's rank | Model favourite |", "|---|---|---|---|---|"]
    so = {"australian-open": 0, "roland-garros": 1, "wimbledon": 2, "us-open": 3}
    for r in T[T.model == "M4"].assign(o=lambda d: d.slug.map(so)).sort_values(["year", "o"]).itertuples(index=False):
        L.append(f"| {r.year} {r.slug} | {r.champion} | {r.p_champion:.1%} | {r.champion_rank} | {r.favourite} ({r.p_favourite:.0%}) |")
    open(os.path.join(OUT, "backtest_report.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
