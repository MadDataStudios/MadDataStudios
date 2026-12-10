# Tennis Slam model

Monte Carlo simulation of men's Grand Slams, built on exact point→game→set→match maths.

## Files
| File | What it does |
|---|---|
| `markov.py` | Exact probabilities: point → game → tiebreak → set → best-of-3/5 match, each Slam's final-set rule by year. Also a point-by-point match simulator. |
| `ratings.py` | Three rating models run in date order: M1 standard Elo, M2 Elo replayed through the best-of-5 maths, M3 a "point-edge" rating learnt from games won. M4 = the blend (final model). |
| `slam_sim.py` | Rebuilds real draws from results, simulates 128-player brackets (20,000+ times), makes random seeded draws. |
| `backtest.py` | Replays every Slam 2005–2022 using only data from before it. Tuned on 2005–12, tested on 2013–22. Writes `output/backtest_report.md`. |
| `forecast.py` | Simulates all four Slams of a season. Injury scenarios with `--avail "Sinner=0.8"`. |
| `big3_stats.py` | Story numbers: streaks, titles by age, era share, the "victims", year-end Elo gaps. |
| `fetch_tennisdata.py` | Pulls 2021→today from tennisdata.app (run on your Mac with your key; cached, capped). |
| `test_model.py`, `check_linking.py` | Sanity tests (all pass). |

## Run order
```bash
python3 test_model.py            # 13 checks, ~3 s
python3 backtest.py              # ~30 s
python3 big3_stats.py
python3 forecast.py --asof 2022-12-31 --year 2023 --tag demo2023   # out-of-sample demo

# For 2027 (after buying the API month):
python3 fetch_tennisdata.py --estimate          # tiny cost: how many units the pull needs
python3 fetch_tennisdata.py --max-units 3000    # 2021 -> today, cached in data/tennisdata/raw
python3 backtest.py && python3 big3_stats.py
python3 forecast.py --year 2027                          # everyone plays
python3 forecast.py --year 2027 --avail "Sinner=0" --tag 2027_no_sinner
```
Needs Python 3 with numpy and pandas.

## Data and credit
- ATP results 2000–2022: github.com/serve-and-volley/atp-world-tour-tennis-data, **CC BY 4.0** (credit on screen and in the description). The data is scraped from atptour.com, so mention that too.
- 2023–2026: tennisdata.app API (check their terms for monetised use first).
- Suggested credit line: *"Data: ATP results via serve-and-volley/atp-world-tour-tennis-data (CC BY 4.0) and tennisdata.app. Model and analysis: [channel]. Not betting advice."*

## Known limits (worth saying on camera)
- Results-only ratings are slow to catch fast risers: in the 2023 demo it underrated a 19-year-old Alcaraz. An age curve is the obvious v2.
- No ratings decay for injury layoffs. Use `--avail` and `--rust` for scenarios (e.g. Sinner).
- Fields are approximated as the 128 strongest active players, not the real entry list. Re-run with the real draw on draw day.
