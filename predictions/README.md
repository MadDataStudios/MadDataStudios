# Prediction ledger

Every forecast shown in a video goes here **before** the event, then gets its `outcome` filled in afterwards. Nothing is deleted or edited after publication: wrong calls stay visible.

| Column | Meaning |
|---|---|
| `date_published` | Date the forecast went public (video upload date) |
| `video` | Folder name in `/videos`, or `backtest` |
| `event` / `market` / `selection` | What was predicted, e.g. *Australian Open 2027 / Champion / Jannik Sinner* |
| `prob` | Model probability, 0–1 |
| `outcome` | `1` happened, `0` didn't, blank = not yet resolved |
| `type` | `live` (published before the event) or `backtest` (historical re-run) |
| `notes` | Model name; AI baselines are logged as `llm:<model>` so my models and the AI models are scored side by side |

The README scorecard (Brier score, log loss, hit rate) is recomputed automatically from this file.

These are model probabilities for analysis and entertainment. **Not betting advice.**
