"""Injury risk, learned from 2000-2022 results.

1. P(miss a Slam): for every Slam, take the top-40 active players by Elo just
   before it and check who is NOT in the draw. A logistic model on layoff length,
   recent retirements/walkovers and recent workload predicts that. (Off-season Nov 20 - Jan 1 is not counted as layoff. Players who
   never played again, i.e. retired for good, are excluded.)
2. P(withdraw/retire during a Slam match): each player's historical rate of
   losing by retirement or walkover, shrunk toward the tour average.
Fitted on 2006-2014 Slams, tested on 2015-2022.
"""
import json, math, os
from collections import defaultdict
import numpy as np, pandas as pd
from load_data import load_all
from ratings import Ratings

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "output")
FEATS = ["log_days_off", "days_off_gt60", "days_off_gt120", "rets_365", "matches_90", "log_matches_365"]


def features(hist, date):
    h = hist
    last = max((d for d, _ in h), default=None)
    days = (date - last).days if last is not None else 999
    if last is not None:  # don't count the Nov 20 - Jan 1 off-season as a layoff
        for y in range(last.year, date.year + 1):
            a, b = max(last, pd.Timestamp(y, 11, 20)), min(date, pd.Timestamp(y + 1, 1, 1))
            if b > a:
                days -= (b - a).days
        days = max(days, 0)
    rets = sum(1 for d, r in h if r and 0 <= (date - d).days <= 365)
    m90 = sum(1 for d, _ in h if 0 <= (date - d).days <= 90)
    m365 = sum(1 for d, _ in h if 0 <= (date - d).days <= 365)
    return dict(days_off=days, log_days_off=math.log1p(days), days_off_gt60=int(days > 60), days_off_gt120=int(days > 120),
                rets_365=rets, matches_90=m90, log_matches_365=math.log1p(m365))


def build(df):
    R = Ratings()
    hist = defaultdict(list)            # pid -> [(date, retired_or_wo_loss)]
    last_play = df.groupby("w_id").date.max().combine(df.groupby("l_id").date.max(), max, fill_value=pd.Timestamp("1900-01-01"))
    md = df[(df.level == "G") & (df.rnd != "Q")]
    draw = {t: set(g.w_id) | set(g.l_id) for t, g in md.groupby("tid")}
    first = md.groupby("tid").date.min().to_dict()
    done, rows = set(), []
    names = dict(zip(df.w_id, df.w_name)); names.update(dict(zip(df.l_id, df.l_name)))
    cols = ["date", "tid", "level", "rnd", "w_id", "l_id", "surface", "status", "w_games", "l_games", "year"]
    for r in df[cols].itertuples(index=False):
        if r.level == "G" and r.rnd != "Q" and r.tid not in done:
            done.add(r.tid)
            d0 = first[r.tid]
            active = [p for p, d in R.last.items() if (d0 - d).days <= 400 and R.n[p] >= 30
                      and last_play.get(p, d0) > d0 + pd.Timedelta(days=180)]   # played again later = not retired for good
            top = sorted(active, key=lambda p: -R.elo[p])[:40]
            for rank, p in enumerate(top, 1):
                f = features(hist[p], d0)
                rows.append(dict(tid=r.tid, year=r.year, pid=p, name=names.get(p), elo_rank=rank,
                                 missed=int(p not in draw[r.tid]), **f))
        R.update(r.w_id, r.l_id, r.surface, r.level, r.status, r.w_games, r.l_games, r.date)
        if r.status != "wo" or True:
            hist[r.w_id].append((r.date, False))
            hist[r.l_id].append((r.date, r.status in ("ret", "wo")))
    return pd.DataFrame(rows)


def retirement_rates(df, alpha=60):
    md = df[(df.level == "G") & (df.rnd != "Q")]
    n = pd.concat([md.w_id, md.l_id]).value_counts()
    bad = md[md.status.isin(["ret", "wo"])].l_id.value_counts()
    base = float(bad.sum() / n.sum())   # per player, per match
    rate = ((bad.reindex(n.index).fillna(0) + alpha * base) / (n + alpha))
    return base, rate


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, brier_score_loss
    df = load_all(); df = df[df.date.dt.year <= 2022]
    A = build(df)
    tr, te = A[A.year.between(2006, 2014)], A[A.year.between(2015, 2022)]
    m = LogisticRegression(C=1.0, max_iter=2000).fit(tr[FEATS], tr.missed)
    p = m.predict_proba(te[FEATS])[:, 1]
    base = tr.missed.mean()
    res = dict(n_train=len(tr), n_test=len(te), base_rate=float(base), auc_test=float(roc_auc_score(te.missed, p)),
               brier_model=float(brier_score_loss(te.missed, p)), brier_base=float(brier_score_loss(te.missed, np.full(len(te), base))))
    # layoff table for the video
    A["layoff"] = pd.cut(A.days_off, [-1, 30, 60, 120, 180, 10000], labels=["<1 month", "1-2 months", "2-4 months", "4-6 months", "6+ months"])
    A["slug"] = A.tid.map(dict(zip(df.tid, df.slug)))
    print(A.pivot_table(index="layoff", columns=A.slug == "australian-open", values="missed", aggfunc=["mean", "size"], observed=True).round(2))
    tab = A.groupby("layoff", observed=True).agg(cases=("missed", "size"), missed_share=("missed", "mean")).reset_index()
    # scenario: a top-5 player off ~6 months (Sinner: last match 12 Jul -> AO ~18 Jan = 190 days), 0 retirements, 0 matches in 90 days
    def scen(days, rets, m90, m365):
        x = pd.DataFrame([dict(log_days_off=math.log1p(days), days_off_gt60=int(days > 60), days_off_gt120=int(days > 120),
                               rets_365=rets, matches_90=m90, log_matches_365=math.log1p(m365))])
        return float(m.predict_proba(x[FEATS])[:, 1][0])
    res["scenario_sinner_ao_148_adj_days_off"] = scen(148, 0, 0, 44)
    res["scenario_sinner_after_exhibition_only"] = scen(148, 0, 0, 44)
    res["scenario_active_top_player"] = scen(14, 0, 14, 60)
    b, rate = retirement_rates(df)
    res["slam_match_ret_or_wo_rate"] = b
    res["coef"] = dict(zip(FEATS, m.coef_[0].round(3).tolist())); res["intercept"] = float(m.intercept_[0])
    json.dump(res, open(os.path.join(OUT, "injury_model.json"), "w"), indent=1)
    tab.to_csv(os.path.join(OUT, "injury_layoff_table.csv"), index=False)
    print(json.dumps(res, indent=1)); print(tab)
    print("highest shrunk retirement rates:", rate.sort_values(ascending=False).head(5).round(3).to_dict())


if __name__ == "__main__":
    main()
