"""Story numbers for the 'Big 3 vs new Big 3' segments.

Results 2000-2022 come from the CC BY dataset; the 16 Slams of 2023-2026 are
listed below by hand (checked against AP/ATP reports, Dec 2026).
When data/tennisdata/ is filled, the rating sections extend to 2026 automatically.
    python3 big3_stats.py   ->  output/big3_stats.md (+ CSVs)
"""
import os

import numpy as np
import pandas as pd

from load_data import load_all
from ratings import Ratings

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")

BORN = {"Roger Federer": "1981-08-08", "Rafael Nadal": "1986-06-03", "Novak Djokovic": "1987-05-22",
        "Andy Murray": "1987-05-15", "Carlos Alcaraz": "2003-05-05", "Jannik Sinner": "2001-08-16",
        "Alexander Zverev": "1997-04-20", "Daniil Medvedev": "1996-02-11", "Stan Wawrinka": "1985-03-28"}
OLD3 = {"Roger Federer", "Rafael Nadal", "Novak Djokovic"}
NEW3 = {"Carlos Alcaraz", "Jannik Sinner", "Alexander Zverev"}
# Slam finals 2023-2026 (date of final, slug, champion, runner-up)
RECENT = [
    ("2023-01-29", "australian-open", "Novak Djokovic", "Stefanos Tsitsipas"),
    ("2023-06-11", "roland-garros", "Novak Djokovic", "Casper Ruud"),
    ("2023-07-16", "wimbledon", "Carlos Alcaraz", "Novak Djokovic"),
    ("2023-09-10", "us-open", "Novak Djokovic", "Daniil Medvedev"),
    ("2024-01-28", "australian-open", "Jannik Sinner", "Daniil Medvedev"),
    ("2024-06-09", "roland-garros", "Carlos Alcaraz", "Alexander Zverev"),
    ("2024-07-14", "wimbledon", "Carlos Alcaraz", "Novak Djokovic"),
    ("2024-09-08", "us-open", "Jannik Sinner", "Taylor Fritz"),
    ("2025-01-26", "australian-open", "Jannik Sinner", "Alexander Zverev"),
    ("2025-06-08", "roland-garros", "Carlos Alcaraz", "Jannik Sinner"),
    ("2025-07-13", "wimbledon", "Jannik Sinner", "Carlos Alcaraz"),
    ("2025-09-07", "us-open", "Carlos Alcaraz", "Jannik Sinner"),
    ("2026-02-01", "australian-open", "Carlos Alcaraz", "Novak Djokovic"),
    ("2026-06-07", "roland-garros", "Alexander Zverev", "Flavio Cobolli"),
    ("2026-07-12", "wimbledon", "Jannik Sinner", "Alexander Zverev"),
    ("2026-09-13", "us-open", "Alexander Zverev", "Ben Shelton"),
]
SLAM_ORDER = {"australian-open": 0, "roland-garros": 1, "wimbledon": 2, "us-open": 3}


def longest_streak(champs, group):
    best = cur = 0
    best_end = None
    for i, c in enumerate(champs):
        cur = cur + 1 if c in group else 0
        if cur > best:
            best, best_end = cur, i
    return best, best_end


def main():
    df = load_all()
    md = df[(df.level == "G") & (df.rnd != "Q")]
    fin = md[md.rnd == "F"].copy()
    fin["final_date"] = fin.date + pd.Timedelta(days=14)
    finals = pd.DataFrame({"date": fin.final_date, "year": fin.year, "slug": fin.slug,
                           "champion": fin.w_name, "runner_up": fin.l_name})
    rec = pd.DataFrame(RECENT, columns=["date", "slug", "champion", "runner_up"])
    rec["date"] = pd.to_datetime(rec.date)
    rec["year"] = rec.date.dt.year
    finals = pd.concat([finals[finals.date < "2023-01-01"], rec], ignore_index=True)
    finals["year"] = finals.year.astype(int)
    finals["o"] = finals.slug.map(SLAM_ORDER)
    finals = finals.sort_values(["year", "o"]).reset_index(drop=True)
    finals.drop(columns="o").to_csv(os.path.join(OUT, "slam_finals_2000_2026.csv"), index=False)

    L = ["# Big 3 vs the new Big 3: the numbers", "",
         "Results 2000-2022: ATP data via github.com/serve-and-volley/atp-world-tour-tennis-data (CC BY 4.0). "
         "2023-2026 Slam finals: entered by hand from AP/ATP reports. Ratings: this project's model.", ""]

    # ---- 1. streaks ----
    ch = finals.champion.tolist()
    lab = [f"{r.year} {r.slug}" for r in finals.itertuples()]
    L += ["## 1. Consecutive Slams won by a group", "", "| Group | Longest run | Ended at |", "|---|---|---|"]
    groups = {"Federer + Nadal + Djokovic": OLD3, "Federer + Nadal": {"Roger Federer", "Rafael Nadal"},
              "Big 3 + Murray": OLD3 | {"Andy Murray"}, "Alcaraz + Sinner": {"Carlos Alcaraz", "Jannik Sinner"},
              "Alcaraz + Sinner + Zverev": NEW3, "Alcaraz + Sinner + Djokovic": {"Carlos Alcaraz", "Jannik Sinner", "Novak Djokovic"}}
    for g, members in groups.items():
        n, end = longest_streak(ch, members)
        L.append(f"| {g} | {n} | {lab[end] if end is not None else '-'} |")
    cur = 0
    for c in reversed(ch):
        if c in NEW3:
            cur += 1
        else:
            break
    L += ["", f"Current run for Alcaraz + Sinner + Zverev: **{cur} straight Slams** (through the 2026 US Open).", ""]

    # ---- 2. share of Slams by era ----
    def share(y0, y1, members):
        s = finals[(finals.year >= y0) & (finals.year <= y1)]
        return int(s.champion.isin(members).sum()), len(s), int((s.champion.isin(members) | s.runner_up.isin(members)).sum())
    L += ["## 2. How much of each era did the group own?", "", "| Window | Group | Titles | Slams | Finals with at least one member |", "|---|---|---|---|---|"]
    for (y0, y1, nm, members) in [(2004, 2022, "Big 3", OLD3), (2008, 2019, "Big 3", OLD3),
                                  (2023, 2026, "Alcaraz/Sinner/Zverev", NEW3), (2024, 2026, "Alcaraz/Sinner/Zverev", NEW3),
                                  (2023, 2026, "Alcaraz/Sinner", {"Carlos Alcaraz", "Jannik Sinner"})]:
        t, n, f = share(y0, y1, members)
        L.append(f"| {y0}-{y1} | {nm} | {t} | {n} | {f} |")

    # ---- 3. titles and finals by age ----
    rows = []
    for p, b in BORN.items():
        b = pd.Timestamp(b)
        for r in finals.itertuples():
            if p in (r.champion, r.runner_up):
                rows.append(dict(player=p, age=(r.date - b).days / 365.25, won=int(r.champion == p)))
    A = pd.DataFrame(rows)
    A.to_csv(os.path.join(OUT, "slam_finals_by_age.csv"), index=False)
    ages = [21, 23, 25, 27, 30, 33, 36]
    L += ["", "## 3. Slam titles (finals) by age", "", "Count of titles won *before* each birthday; finals in brackets.", "",
          "| Player | " + " | ".join(f"by {a}" for a in ages) + " | Total |", "|---|" + "---|" * (len(ages) + 1)]
    for p in BORN:
        s = A[A.player == p]
        cells = [f"{int(s[s.age < a].won.sum())} ({len(s[s.age < a])})" for a in ages]
        L.append(f"| {p} | " + " | ".join(cells) + f" | {int(s.won.sum())} ({len(s)}) |")

    # ---- 4. the era's other champions ----
    era = finals[(finals.year >= 2004) & (finals.year <= 2022) & ~finals.champion.isin(OLD3)]
    L += ["", "## 4. Everyone else who won a Slam in the Big 3 era (2004-2022)", ""]
    for p, n in era.champion.value_counts().items():
        yrs = ", ".join(f"{r.year} {r.slug}" for r in era[era.champion == p].itertuples())
        L.append(f"- **{p}**: {n} ({yrs})")

    # Slam matches lost to the Big 3 (the 'victims')
    m = md[(md.year >= 2004) & (md.status != "wo")]
    vict = m[m.w_name.isin(OLD3) & ~m.l_name.isin(OLD3)].l_name.value_counts().head(12)
    L += ["", "Players who lost the most Slam matches to the Big 3 (2004-2022):", "", "| Player | Slam losses to Big 3 |", "|---|---|"]
    L += [f"| {p} | {n} |" for p, n in vict.items()]
    b3 = m[m.w_name.isin(OLD3) | m.l_name.isin(OLD3)]
    for p in sorted(OLD3):
        s = b3[(b3.w_name == p) | (b3.l_name == p)]
        w = int((s.w_name == p).sum()); l = int((s.l_name == p).sum())
        L.append(f"\n{p}: Slam main-draw record 2004-2022 in this data **{w}-{l} ({w/(w+l):.1%})**")

    # ---- 5. head to head inside the Big 3 ----
    L += ["", "## 5. Head-to-head inside the Big 3 (tour-level matches 2000-2022 in this data)", "",
          "Note: this dataset leaves out Davis Cup and some team events. For the video quote the official ATP "
          "head-to-heads (Djokovic-Nadal 31-29, Djokovic-Federer 27-23, Nadal-Federer 24-16).", ""]
    allm = df[df.status != "wo"]
    names = sorted(OLD3)
    for i in range(3):
        for j in range(i + 1, 3):
            a, b = names[i], names[j]
            s = allm[((allm.w_name == a) & (allm.l_name == b)) | ((allm.w_name == b) & (allm.l_name == a))]
            L.append(f"- {a} {int((s.w_name == a).sum())} - {int((s.w_name == b).sum())} {b}")

    # ---- 6. rating dominance: gap between the top 3 and No. 4 ----
    R = Ratings()
    ye = []
    cols = ["date", "w_id", "l_id", "surface", "level", "status", "w_games", "l_games"]
    df2 = df.sort_values("date")
    name_of = dict(zip(df2.w_id, df2.w_name)); name_of.update(dict(zip(df2.l_id, df2.l_name)))
    years = sorted(df2.date.dt.year.unique())
    idx = 0
    arr = df2[cols].to_numpy()
    dates = df2.date.dt.year.to_numpy()
    for y in years:
        while idx < len(arr) and dates[idx] <= y:
            d, w, l, sf, lv, st, wg, lg = arr[idx]
            R.update(w, l, sf, lv, st, wg, lg, d)
            idx += 1
        act = [p for p, dl in R.last.items() if dl.year == y and R.n[p] >= 20]
        top = sorted(act, key=lambda p: -R.elo[p])[:10]
        ye.append(dict(year=y, **{f"no{k+1}": name_of.get(p) for k, p in enumerate(top)},
                       **{f"elo{k+1}": round(R.elo[p]) for k, p in enumerate(top)}))
    Y = pd.DataFrame(ye)
    Y["gap_top3_avg_to_no4"] = (Y[["elo1", "elo2", "elo3"]].mean(axis=1) - Y.elo4).round()
    Y.to_csv(os.path.join(OUT, "year_end_elo_top10.csv"), index=False)
    L += ["", "## 6. Year-end Elo: how far clear were the top 3?", "",
          "(Elo points; 100 points ~ a 64% favourite. Extends to 2026 once tennisdata.app data is added.)", "",
          "| Year | No. 1 | No. 2 | No. 3 | No. 4 | Top-3 avg minus No. 4 |", "|---|---|---|---|---|---|"]
    for r in Y.itertuples():
        L.append(f"| {r.year} | {r.no1} ({r.elo1}) | {r.no2} ({r.elo2}) | {r.no3} ({r.elo3}) | {r.no4} ({r.elo4}) | {r.gap_top3_avg_to_no4:.0f} |")
    open(os.path.join(OUT, "big3_stats.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:60]))


if __name__ == "__main__":
    main()
