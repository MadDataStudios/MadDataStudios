"""Pull ATP tour-level results 2021 -> today from tennisdata.app and save them in
the model's normalised format: data/tennisdata/matches_tennisdata.csv

Run on YOUR Mac (the API key lives in ../tennis-api-test/.env):

    python3 fetch_tennisdata.py --estimate          # free: 1 call per year to count pages
    python3 fetch_tennisdata.py --max-units 3000    # the real pull (paid plan)
    python3 fetch_tennisdata.py --offline           # rebuild CSV from cache only, 0 units

2021-2022 overlaps the CC BY dataset on purpose: those matches are used to link
the two sources' player IDs (so Alcaraz/Sinner keep their history).
Every response is cached in data/tennisdata/raw/, so nothing is paid for twice.
Only results endpoints are called. No odds.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
OUTDIR = os.path.join(ROOT, "data", "tennisdata")
RAW = os.path.join(OUTDIR, "raw")
BASE = "https://api.tennisdata.app/v1/atp/matches"

SLAM_WORDS = {"australian open": "australian-open", "french open": "roland-garros",
              "roland garros": "roland-garros", "wimbledon": "wimbledon", "us open": "us-open"}
MASTERS = ["indian wells", "miami", "monte carlo", "madrid", "rome", "canada", "montreal",
           "toronto", "cincinnati", "shanghai", "paris", "monte-carlo"]
RND = {"1/64-finals": ("R128", 1), "1/32-finals": ("R64", 2), "1/16-finals": ("R32", 3),
       "1/8-finals": ("R16", 4), "quarter-finals": ("QF", 5), "quarterfinals": ("QF", 5),
       "semi-finals": ("SF", 6), "semifinals": ("SF", 6), "final": ("F", 7)}


def api_key():
    k = os.environ.get("TENNISDATA_API_KEY")
    env = os.path.join(ROOT, "tennis-api-test", ".env")
    if not k and os.path.exists(env):
        for line in open(env):
            if line.strip().startswith("TENNISDATA_API_KEY="):
                k = line.split("=", 1)[1].strip().strip('"').strip("'")
    return k


class Client:
    def __init__(self, max_units, offline=False):
        self.key = api_key()
        self.max_units = max_units
        self.spent = 0
        self.offline = offline
        os.makedirs(RAW, exist_ok=True)

    def get(self, params):
        url = BASE + "?" + urllib.parse.urlencode(params)
        path = os.path.join(RAW, hashlib.sha1(url.encode()).hexdigest()[:16] + ".json")
        if os.path.exists(path):
            return json.load(open(path))["body"]
        if self.offline:
            return None
        if self.spent >= self.max_units:
            raise SystemExit(f"unit cap {self.max_units} reached; re-run to continue from cache")
        if not self.key:
            raise SystemExit("no TENNISDATA_API_KEY found")
        req = urllib.request.Request(url, headers={"tdapp-api-key": self.key,
                                                   "Accept": "application/json",
                                                   "User-Agent": "tennis-model/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                body = json.load(r)
                status = r.status
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 429):
                raise SystemExit(f"stopped: HTTP {e.code}")
            body, status = {"error": str(e)}, e.code
        self.spent += 1
        json.dump({"url": url, "status": status, "body": body}, open(path, "w"))
        time.sleep(0.4)  # stay under 3 requests/second
        return body


def classify(m):
    t = (m.get("tournament") or {})
    name = (t.get("name") or "").lower()
    cat = (t.get("category") or "").lower()
    if cat != "atp" or "doubles" in name or "davis" in name or "laver" in name:
        return None
    slug = None
    level = "A"
    for w, s in SLAM_WORDS.items():
        if w in name:
            slug, level = s, "G"
    if level == "A" and any(w in name for w in MASTERS) and "chall" not in name:
        level = "M"
    if "finals" in name and ("turin" in name or "atp finals" in name) and "next gen" not in name:
        level = "F"
    return slug or re.sub(r"[^a-z0-9]+", "-", name.replace(" atp", "")).strip("-"), level


def normalise(m):
    c = classify(m)
    if not c or m.get("status") != "finished":
        return None
    slug, level = c
    name = (m.get("tournament") or {}).get("name", "")
    rnd_raw = (m.get("round") or "").lower()
    qual = "qualif" in name.lower() or "qualif" in rnd_raw
    default = ("RR", 4) if (level == "F" or "group" in rnd_raw or "robin" in rnd_raw) else ("Q", 0)
    rnd, order = ("Q", 0) if qual else RND.get(rnd_raw, default)
    sc = m.get("scores") or {}
    sets = sc.get("sets") or []
    hw = m.get("winner") == "home"
    W, L = (m["home_player"], m["away_player"]) if hw else (m["away_player"], m["home_player"])
    wk, lk = ("home_score", "away_score") if hw else ("away_score", "home_score")
    wg = sum((s.get(wk) or 0) for s in sets)
    lg = sum((s.get(lk) or 0) for s in sets)
    parts = []
    for s in sets:
        a, b = s.get(wk) or 0, s.get(lk) or 0
        tb = s.get("home_tiebreak") if hw else s.get("away_tiebreak")
        tb_l = s.get("away_tiebreak") if hw else s.get("home_tiebreak")
        parts.append(f"{a}{b}" + (f"({min(tb, tb_l)})" if tb is not None and tb_l is not None else ""))
    extra = (m.get("status_extra") or "").lower()
    status = "wo" if ("walkover" in extra or not sets) else ("ret" if "retire" in extra else "ok")
    need = 3 if (level == "G" and not qual) else 2
    if status == "ok" and max(sc.get("home_set_score") or 0, sc.get("away_set_score") or 0) < need:
        status = "ret"
    date = dt.datetime.utcfromtimestamp(m["start_timestamp"]).date()
    surf = (m.get("surface") or "hard").lower()
    surf = surf if surf in ("hard", "clay", "grass") else "hard"
    return dict(date=date.isoformat(), tid=f"{date.year}-{slug}", slug=slug, level=level, surface=surf,
                rnd=rnd, rnd_order=order, best_of=5 if (level == "G" and not qual) else 3,
                w_id="td" + str(W["local_id"]), l_id="td" + str(L["local_id"]),
                w_name=W["name"], l_name=L["name"], score=" ".join(parts),
                w_games=wg, l_games=lg, status=status, match_order=0, year=date.year,
                w_rank=W.get("rank"), l_rank=L.get("rank"), source="tennisdata")


def pull(client, start, end, estimate=False):
    rows = []
    d = start
    while d <= end:
        e = min(d + dt.timedelta(days=6), end)
        page = 1
        while True:
            body = client.get({"from": d.isoformat(), "to": e.isoformat(), "status": "finished", "page": page})
            if body is None:
                break
            data = body.get("data") or []
            for m in data:
                r = normalise(m)
                if r:
                    rows.append(r)
            meta = body.get("meta") or {}
            if estimate:
                print(f"{d}..{e}: {meta.get('total_pages')} pages; remaining units {meta.get('requests_remaining')}")
                return rows
            if not meta.get("has_next"):
                break
            page += 1
        d = e + dt.timedelta(days=1)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default=dt.date.today().isoformat())
    ap.add_argument("--max-units", type=int, default=50)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--estimate", action="store_true")
    a = ap.parse_args()
    c = Client(a.max_units, a.offline)
    start, end = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)
    if a.estimate:
        # one week per year -> pages/week x 52 ~= units per year
        for y in range(start.year, end.year + 1):
            pull(c, dt.date(y, 3, 2), dt.date(y, 3, 8), estimate=True)
        print("units per year ~= pages-per-week x 52. Spent:", c.spent)
        return
    rows = pull(c, start, end)
    import csv
    os.makedirs(OUTDIR, exist_ok=True)
    out = os.path.join(OUTDIR, "matches_tennisdata.csv")
    if rows:
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"{len(rows)} tour-level matches -> {out}; units spent this run: {c.spent}")


if __name__ == "__main__":
    sys.exit(main())
