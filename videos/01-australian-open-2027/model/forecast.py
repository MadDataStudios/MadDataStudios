"""Simulate all four men's Slams of a season.

    # the real thing, once 2023-2026 data is in data/tennisdata/:
    python3 forecast.py --year 2027 --avail "Sinner=0.8"

    # honest out-of-sample demo with data that stops at end-2022:
    python3 forecast.py --asof 2022-12-31 --year 2023 --tag demo2023

How it works
- Ratings are run up to --asof with the settings chosen in the backtest.
- Field = the 128 strongest players active in the last 12 months on that surface
  (entry lists, qualifiers and wildcards are approximated).
- Draw unknown -> each of --draws random draws follows the Slam seeding rules;
  seeds come from the latest ATP ranking in the data when available.
- Later Slams are further away, so each player's rating gets random form noise
  that grows with time (AO none, RG/W/USO more).
- --avail "Name=prob" sets the chance a player turns up (injury scenarios).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import math
import markov
import injury
import slam_sim
from load_data import load_all
from ratings import run, SURF

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
SLAMS = [("australian-open", "Australian Open", "hard", 1, 0.000),
         ("roland-garros", "Roland Garros", "clay", 5, 0.010),
         ("wimbledon", "Wimbledon", "grass", 7, 0.012),
         ("us-open", "US Open", "hard", 8, 0.014)]


def parse_kv(s):
    out = {}
    for part in (s or "").split(","):
        if "=" in part:
            k, v = part.split("=")
            out[k.strip().lower()] = float(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default=None)
    ap.add_argument("--year", type=int, default=2027)
    ap.add_argument("--sims", type=int, default=40000)
    ap.add_argument("--draws", type=int, default=400)
    ap.add_argument("--avail", default="", help='e.g. "Sinner=0.8,Nadal=0"')
    ap.add_argument("--rust", default="", help='point-edge penalty, e.g. "Sinner=0.01"')
    ap.add_argument("--tag", default=None)
    ap.add_argument("--no-injury", action="store_true", help="ignore the layoff model (everyone turns up)")
    a = ap.parse_args()
    tag = a.tag or str(a.year)
    summ = json.load(open(os.path.join(OUT, "backtest_summary.json")))
    p = summ["params"]
    params = dict(kmin=p["kmin"], n0=p["n0"])
    c2, c3, wb = p["c2"], p["c3"], summ["blend_weight_M2"]

    df = load_all(asof=a.asof)
    asof = df.date.max()
    print(f"data through {asof.date()} ({len(df):,} matches)")
    _, _, R = run(df, params, snapshot_slams=False)

    names = pd.concat([df[["w_id", "w_name", "date"]].set_axis(["id", "name", "date"], axis=1),
                       df[["l_id", "l_name", "date"]].set_axis(["id", "name", "date"], axis=1)])
    name_of = names.sort_values("date").groupby("id").name.last().to_dict()
    # latest ATP ranking seen (tennisdata rows carry it)
    rank_of = {}
    if "w_rank" in df:
        rk = pd.concat([df[["w_id", "w_rank", "date"]].set_axis(["id", "rank", "date"], axis=1),
                        df[["l_id", "l_rank", "date"]].set_axis(["id", "rank", "date"], axis=1)]).dropna()
        rank_of = rk.sort_values("date").groupby("id")["rank"].last().to_dict()
    recent = df[(df.date > asof - pd.Timedelta(days=365)) & (df.status != "wo")]
    n_recent = pd.concat([recent.w_id, recent.l_id]).value_counts()
    active = [pid for pid in R.last if n_recent.get(pid, 0) >= 8 and R.n[pid] >= 15]

    # injury / layoff model: P(miss the AO) from each player's layoff, learned in injury.py
    inj = json.load(open(os.path.join(OUT, "injury_model.json")))
    hist = {}
    for r in df[["date", "w_id", "l_id", "status"]].itertuples(index=False):
        hist.setdefault(r.w_id, []).append((r.date, False))
        hist.setdefault(r.l_id, []).append((r.date, r.status in ("ret", "wo")))
    ao_start = pd.Timestamp(a.year, 1, 18)
    def p_miss_ao(pid):
        f = injury.features(hist.get(pid, []), ao_start)
        z = inj["intercept"] + sum(inj["coef"][k] * f[k] for k in injury.FEATS)
        return 1 / (1 + math.exp(-z))
    avail = parse_kv(a.avail)
    rust = parse_kv(a.rust)

    def lookup(d, pid, default):
        nm = str(name_of.get(pid, "")).lower()
        for k, v in d.items():
            if k in nm:
                return v
        return default

    rng = np.random.default_rng(2027)
    tables, title = [], {}
    for slug, label, surf, month, sigma in SLAMS:
        final = markov.slam_final_set_rule(slug, a.year)
        snap = R.snapshot(active, surf)
        for pid in active:
            snap[pid]["x"] -= lookup(rust, pid, 0.0)
            snap[pid]["x_s"] -= lookup(rust, pid, 0.0)
        # strength vs a fixed reference player, to pick the field
        ref = {"elo": 1500.0, "elo_s": 1500.0, "x": 0.0, "x_s": 0.0}
        ids = list(active)
        P_ref = slam_sim.prob_matrix({**snap, "_ref": ref}, ids + ["_ref"], "M4", surf, final, wb, c2, c3)[:-1, -1]
        order = [ids[i] for i in np.argsort(-P_ref)]
        field = order[:128]
        seeds_by = sorted(field, key=lambda i: (rank_of.get(i, 9999), -P_ref[ids.index(i)]))
        elo_sd = np.std([snap[i]["elo"] for i in field]) / max(np.std([snap[i]["x"] for i in field]), 1e-6)
        base_absent = (lambda i: p_miss_ao(i)) if (slug == "australian-open" and not a.no_injury) else (lambda i: 0.0 if a.no_injury else 0.04)
        absent = np.array([1 - lookup(avail, i, 1 - base_absent(i)) for i in field])
        if slug == "australian-open":
            top_out = sorted(((absent[k], name_of.get(i, i)) for k, i in enumerate(field)), reverse=True)[:5]
            print("  most likely to miss the AO (layoff model):", ", ".join(f"{n} {p:.0%}" for p, n in top_out))
        acc = np.zeros((128, len(slam_sim.ROUNDS)))
        per = max(1, a.sims // a.draws)
        for d in range(a.draws):
            draw = slam_sim.seeded_random_draw(seeds_by, rng)
            s2 = {}
            for pid in draw:
                e = rng.normal(0, sigma) if sigma > 0 else 0.0
                v = dict(snap[pid])
                v["x"] += e; v["x_s"] += e
                v["elo"] += e * elo_sd; v["elo_s"] += e * elo_sd
                s2[pid] = v
            P = slam_sim.prob_matrix(s2, draw, "M4", surf, final, wb, c2, c3)
            ab = np.array([absent[field.index(pid)] for pid in draw])
            reach = slam_sim.simulate(P, per, seed=int(rng.integers(1 << 31)), absent=ab)
            for k, pid in enumerate(draw):
                acc[field.index(pid)] += reach[k]
        acc /= a.draws
        t = pd.DataFrame(acc[:, 3:], columns=slam_sim.ROUNDS[3:])
        t.insert(0, "player", [name_of.get(i, i) for i in field])
        t.insert(0, "slam", label)
        t = t.sort_values("W", ascending=False)
        tables.append(t)
        for r in t.itertuples(index=False):
            title.setdefault(r.player, {})[label] = r.W
        print(f"{label}: " + ", ".join(f"{r.player} {r.W:.1%}" for r in t.head(6).itertuples()))

    allt = pd.concat(tables)
    os.makedirs(OUT, exist_ok=True)
    allt.to_csv(os.path.join(OUT, f"forecast_{tag}_all_rounds.csv"), index=False)
    T = pd.DataFrame(title).T.fillna(0)
    T["expected_slams"] = T.sum(axis=1)
    T["p_at_least_one"] = 1 - np.prod(1 - T[[s[1] for s in SLAMS]].values, axis=1)
    T = T.sort_values("expected_slams", ascending=False)
    T.to_csv(os.path.join(OUT, f"forecast_{tag}_titles.csv"))
    L = [f"# Slam forecast {a.year} (data through {asof.date()})", "",
         f"{a.sims:,} simulated tournaments per Slam over {a.draws} random seeded draws. "
         f"Availability: layoff model for the AO{' (off)' if a.no_injury else ''}, 4% elsewhere; overrides: {a.avail or 'none'}. Not betting advice.", "",
         "| Player | " + " | ".join(s[1] for s in SLAMS) + " | Expected Slams | At least one |",
         "|---|" + "---|" * (len(SLAMS) + 2)]
    for pl, r in T.head(15).iterrows():
        L.append(f"| {pl} | " + " | ".join(f"{r[s[1]]:.1%}" for s in SLAMS) +
                 f" | {r.expected_slams:.2f} | {r.p_at_least_one:.0%} |")
    for t in tables:
        L += ["", f"## {t.slam.iloc[0]}: chance of reaching each round", "",
              "| Player | R16 | QF | SF | Final | Title |", "|---|---|---|---|---|---|"]
        for r in t.head(16).itertuples(index=False):
            L.append(f"| {r.player} | {r.R16:.0%} | {r.QF:.0%} | {r.SF:.0%} | {r.F:.0%} | {r.W:.1%} |")
    open(os.path.join(OUT, f"forecast_{tag}.md"), "w").write("\n".join(L) + "\n")
    print("wrote", os.path.join(OUT, f"forecast_{tag}.md"))


if __name__ == "__main__":
    main()
