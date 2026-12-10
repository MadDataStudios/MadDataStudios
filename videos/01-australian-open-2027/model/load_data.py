"""Load match results into one normalised table.

Sources
-------
1. data/atp_ccby/  ATP tour-level results 2000-2022 from
   github.com/serve-and-volley/atp-world-tour-tennis-data  (CC BY 4.0)
2. data/tennisdata/matches_tennisdata.csv  (optional) 2023-2026 results pulled
   from the tennisdata.app API with fetch_tennisdata.py, already normalised.

Normalised columns:
  date, tid, slug, level (G=Slam, M=Masters, F=Finals, A=other), surface,
  rnd, rnd_order, best_of, w_id, l_id, w_name, l_name, score,
  w_games, l_games, status (ok / ret / wo), source
"""
import glob
import os
import re
import unicodedata

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")

T_COLS = ("tourney_year_id tourney_order tourney_type tourney_name tourney_id tourney_slug "
          "tourney_location tourney_date year tourney_month tourney_day tourney_singles_draw "
          "tourney_doubles_draw tourney_conditions tourney_surface tourney_fin_commit_raw currency "
          "tourney_fin_commit tourney_url_suffix singles_winner_name singles_winner_url "
          "singles_winner_player_slug singles_winner_player_id doubles_winner_1_name "
          "doubles_winner_1_url doubles_winner_1_player_slug doubles_winner_1_player_id "
          "doubles_winner_2_name doubles_winner_2_url doubles_winner_2_player_slug "
          "doubles_winner_2_player_id").split()
M_COLS = ("tourney_year_id tourney_order tourney_name tourney_slug tourney_url_suffix start_date "
          "start_year start_month start_day end_date end_year end_month end_day currency prize_money "
          "match_index tourney_round_name round_order match_order winner_name winner_player_id "
          "winner_slug loser_name loser_player_id loser_slug winner_seed loser_seed "
          "match_score_tiebreaks winner_sets_won loser_sets_won winner_games_won loser_games_won "
          "winner_tiebreaks_won loser_tiebreaks_won match_id match_stats_url_suffix").split()

RND_ORDER = {"3rd Round Qualifying": 0, "2nd Round Qualifying": -1, "1st Round Qualifying": -2,
             "Round of 128": 1, "Round of 64": 2, "Round of 32": 3, "Round of 16": 4,
             "Round Robin": 4, "Quarter-Finals": 5, "Semi-Finals": 6, "Olympic Bronze": 6.5,
             "3rd/4th Place Match": 6.5, "Finals": 7}
RND_SHORT = {"Round of 128": "R128", "Round of 64": "R64", "Round of 32": "R32",
             "Round of 16": "R16", "Quarter-Finals": "QF", "Semi-Finals": "SF", "Finals": "F",
             "Round Robin": "RR"}
LEVEL = {"Grand Slam": "G", "Masters 1000": "M", "ATP Finals": "F"}
SLAMS = ["australian-open", "roland-garros", "wimbledon", "us-open"]


def _games(score):
    """Sum games from an ATP score string like '76(5) 36 64'."""
    w = l = 0
    for tok in str(score).split():
        tok = re.sub(r"\(.*?\)", "", tok)
        if not tok.isdigit():
            continue
        if len(tok) == 2:
            a, b = int(tok[0]), int(tok[1])
        elif len(tok) == 3:  # e.g. 108 = 10-8 ; 810 = 8-10
            a, b = (int(tok[:2]), int(tok[2])) if tok[:2] in ("10", "11") else (int(tok[0]), int(tok[1:]))
        elif len(tok) == 4:
            a, b = int(tok[:2]), int(tok[2:])
        else:
            continue
        w += a
        l += b
    return w, l


def load_ccby():
    d = os.path.join(DATA, "atp_ccby")
    t = pd.concat([pd.read_csv(f, header=None, names=T_COLS, low_memory=False)
                   for f in sorted(glob.glob(os.path.join(d, "tournaments_*.csv")))])
    m = pd.concat([pd.read_csv(f, header=None, names=M_COLS, low_memory=False)
                   for f in sorted(glob.glob(os.path.join(d, "match_scores_*.csv")))])
    t = t[["tourney_year_id", "tourney_type", "tourney_surface"]].drop_duplicates("tourney_year_id")
    m = m.merge(t, on="tourney_year_id", how="left")
    m = m[m.tourney_round_name.isin(RND_ORDER)]
    m = m[~m.tourney_type.isin(["Laver Cup"])]
    out = pd.DataFrame({
        "date": pd.to_datetime(m.start_date, format="%Y.%m.%d", errors="coerce"),
        "tid": m.tourney_year_id, "slug": m.tourney_slug,
        "level": m.tourney_type.map(LEVEL).fillna("A"),
        "surface": m.tourney_surface.str.lower().fillna("hard"),
        "rnd": m.tourney_round_name.map(lambda r: RND_SHORT.get(r, "Q")),
        "rnd_order": m.tourney_round_name.map(RND_ORDER),
        "w_id": m.winner_player_id, "l_id": m.loser_player_id,
        "w_name": m.winner_name, "l_name": m.loser_name,
        "score": m.match_score_tiebreaks.astype(str),
        "match_order": m.match_order,
    })
    out["year"] = out.date.dt.year
    sc = out.score.str.upper()
    out["status"] = "ok"
    out.loc[sc.str.contains("RET|DEF|ABN|UNFINISHED"), "status"] = "ret"
    out.loc[sc.str.contains("W/O|WALKOVER") | (sc.str.strip().isin(["", "NAN"])), "status"] = "wo"
    g = out.score.map(_games)
    out["w_games"] = [a for a, _ in g]
    out["l_games"] = [b for _, b in g]
    is_slam = (out.level == "G") & (out.rnd != "Q")
    out["best_of"] = 3
    out.loc[is_slam, "best_of"] = 5
    # 2001-2007 Masters finals were best of five; minor, ignored
    out["source"] = "atp_ccby"
    return out


def name_key(name, abbreviated):
    """'Alexander Zverev' and 'Zverev A.' -> 'zverev_a'."""
    name = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().strip()
    parts = name.split()
    if not parts:
        return ""
    if abbreviated:
        surname, init = (" ".join(parts[:-1]), parts[-1][0]) if len(parts) > 1 else (name, "")
    else:
        surname, init = parts[-1], parts[0][0]
    return re.sub(r"[^a-z]", "", surname.split()[-1].lower()) + "_" + init.lower()


def link_ids(cc, td):
    """Map tennisdata IDs to CC BY IDs using matches present in both sources (2021-22)."""
    a = cc[cc.date >= "2021-01-01"].assign(wk=lambda d: d.w_name.map(lambda n: name_key(n, False)),
                                           lk=lambda d: d.l_name.map(lambda n: name_key(n, False)))
    b = td[td.date <= cc.date.max()].assign(wk=lambda d: d.w_name.map(lambda n: name_key(n, True)),
                                            lk=lambda d: d.l_name.map(lambda n: name_key(n, True)))
    j = b.merge(a, on=["wk", "lk", "w_games", "l_games"], suffixes=("_td", "_cc"))
    j = j[(j.date_td - j.date_cc).abs() <= pd.Timedelta(days=16)]
    pairs = pd.concat([j[["w_id_td", "w_id_cc"]].set_axis(["td", "cc"], axis=1),
                       j[["l_id_td", "l_id_cc"]].set_axis(["td", "cc"], axis=1)])
    mapping = pairs.groupby("td").cc.agg(lambda s: s.mode().iloc[0]).to_dict()
    return mapping


def load_all(asof=None):
    df = load_ccby()
    extra = os.path.join(DATA, "tennisdata", "matches_tennisdata.csv")
    if os.path.exists(extra):
        td = pd.read_csv(extra, parse_dates=["date"])
        mapping = link_ids(df, td)
        td["w_id"] = td.w_id.map(lambda i: mapping.get(i, i))
        td["l_id"] = td.l_id.map(lambda i: mapping.get(i, i))
        print(f"linked {len(mapping)} tennisdata player IDs to the CC BY dataset")
        cutoff = df.date.max()
        td = td[td.date > cutoff]
        df = pd.concat([df, td], ignore_index=True)
    if asof is not None:
        df = df[df.date <= pd.Timestamp(asof)]
    df = df.dropna(subset=["date", "w_id", "l_id"])
    df = df.sort_values(["date", "tid", "rnd_order", "match_order"], kind="stable").reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = load_all()
    print(len(df), df.date.min().date(), df.date.max().date())
    print(df.status.value_counts())
    print(df[(df.level == "G")].groupby("year").tid.nunique())
