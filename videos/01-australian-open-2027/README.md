# I Simulated the 2027 Australian Open 40,000 Times

**▶ Watch:** _link added on release_ · **Published:** January 2027

## The question
Can a model built on public results pick the 2027 Australian Open champion, and how confident should it be?

## Data
| Source | Coverage | Licence |
|---|---|---|
| [serve-and-volley/atp-world-tour-tennis-data](https://github.com/serve-and-volley/atp-world-tour-tennis-data) | ATP results 1968–2022, match stats 1991–2022 | CC BY 4.0 |
| tennisdata.app API | Results after Nov 2022 | API terms; raw data not redistributed |

Raw data is not committed. `model/fetch_tennisdata.py` rebuilds the cache (needs your own `TENNISDATA_API_KEY` in `.env`).

## Method
- **Point → game → set → match**: exact Markov chain, with each year's Slam final-set rules.
- **Ratings**: surface-blended Elo, a point-edge rating learned from game share, and a logistic blend; Glicko and LightGBM tested in a model bake-off.
- **Draw**: 128-player bracket, seeded random draws, 40,000 simulations.
- **Injury risk**: logistic model on layoff length (AUC 0.89, 2015–22) for players returning from time off.

## Did it work? (backtest: tuned 2005–12, tested 2013–22)
| Metric | Final model | Standard Elo |
|---|---|---|
| Match log loss | **0.5159** | 0.5191 |
| Champion was the model's favourite | 20 of 39 Slams | – |
| Champion in the model's top 3 | 34 of 39 Slams | – |
| Beats Elo in bootstrap resamples | 97% | – |

Time-machine test: using data only up to Nov 2022, the model gave Djokovic 48% for the 2023 Australian Open (he won). See [`/predictions/ledger.csv`](../../predictions/ledger.csv).

## Forecast
_Added on release; also logged in the ledger before the tournament starts._

## Limitations
- Players returning from long layoffs are the least predictable; the injury model widens, not fixes, that uncertainty.
- No in-tournament updating yet (planned).

## Reproduce
```bash
pip install -r requirements.txt
cd videos/01-australian-open-2027/model
python test_model.py      # 13 sanity checks
python backtest.py        # rebuilds the backtest report
python forecast.py --year 2027 --sims 40000
```
