<p align="center">
  <img src="assets/banner.svg" alt="Mad Data Studios: data, decoded with models I build, test and publish" width="100%">
</p>

<p align="center">
  <a href="https://www.youtube.com/@MadDataStudios"><img src="https://img.shields.io/badge/YouTube-Mad%20Data%20Studios-7350C4?logo=youtube&logoColor=white" alt="YouTube"></a>
  <a href="https://github.com/MadDataStudios"><img src="https://img.shields.io/badge/GitHub-MadDataStudios-15111C?logo=github&logoColor=white" alt="GitHub"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-15111C?logo=python&logoColor=E0B04A" alt="Python">
  <img src="https://img.shields.io/badge/forecasts-scored%20in%20public-E0B04A" alt="Forecasts scored in public">
</p>

**Mad Data Studios** is a YouTube channel where every video is built on something I engineered: statistical models, simulations and machine learning, plus AI systems (LLM evaluations, retrieval-augmented analysts, agents and computer vision), applied to sports, economics, entertainment and whatever else the data can explain. This repo is the lab behind the videos: the code, the backtests, and a public record of every prediction I've made, right or wrong.

## ▶ Latest videos
<!-- VIDEOS:START -->
_First video coming January 2027: "I Simulated the 2027 Australian Open 40,000 Times"._
<!-- VIDEOS:END -->

## 📊 Prediction scorecard
Every probability shown on screen is logged in [`predictions/ledger.csv`](predictions/ledger.csv) before the event and scored after it. No deleting misses.
<!-- SCORECARD:START -->
_No live forecasts resolved yet (0 pending). Backtest results are in each video's folder._
<!-- SCORECARD:END -->

## 🧪 Projects
| # | Video | Question | Method | Headline result | Code |
|---|---|---|---|---|---|
| 01 | Australian Open 2027 simulation | Who wins the 2027 Australian Open? | Point-by-point Markov model + surface-weighted Elo/Glicko blend, 40,000 bracket sims, injury-risk model | Backtest 2013–22: champion in model's top 3 at 34 of 39 Slams; beats standard Elo on log loss in 97% of resamples | [`videos/01-australian-open-2027`](videos/01-australian-open-2027) |
| 02 | Is there a new Big 3? | How do Alcaraz and Sinner compare to Federer, Nadal and Djokovic at the same age? | Era comparison, titles by age, Elo peaks | _In production_ | _soon_ |
| 03 | Super Bowl LXI prediction | Who wins on 14 Feb 2027? | _Team ratings + game sim (in development)_ | _soon_ | _soon_ |

## 🛠️ How every video is made
```
question ──► data (licensed / open) ──► model ──► backtest vs. a simple baseline ──► forecast ──► ledger ──► video
```
1. **Backtest first.** A model only makes it on screen if it beats a simple baseline on past seasons it never saw.
2. **Probabilities, not picks.** Forecasts are shown as chances, with uncertainty.
3. **Open code, respected data.** Code is MIT-licensed; data is used under each source's terms (see [`docs/data-sources.md`](docs/data-sources.md)).
4. **AI gets graded too.** When I use an LLM or an agent, it faces the same backtests and the same public ledger as my statistical models.
5. **No betting odds, no betting advice.**

Methods in more depth: [`docs/methods.md`](docs/methods.md) · Tools I use: [`docs/toolkit.md`](docs/toolkit.md)

## 👋 About
I'm Madhan Subramanian, a data scientist and AI engineer who makes videos. I build the models and AI tools, write and narrate the scripts, and animate the explainers myself (Python, LightGBM, PyTorch, open-weight LLMs, Remotion).
**Open to roles in data science, AI/ML engineering and sports analytics.** Reach me at [maddatastudios@gmail.com](mailto:maddatastudios@gmail.com) or on [YouTube](https://www.youtube.com/@MadDataStudios).

<sub>Model probabilities are for analysis and entertainment. Not betting advice.</sub>
