# Model bake-off (test set: 2013-2022 Slam matches, fitted on 2005-2012)

4,931 test matches. Lower log loss / Brier / ECE = better. 'Beats M4' = share of 2,000 resamples of whole Slams where the model has lower log loss than the current blend.

| Model | Log loss | Brier | Accuracy | Calibration error (ECE) | Beats M4 |
|---|---|---|---|---|---|
| Average of M4 + Glicko + LightGBM | 0.5135 | 0.1712 | 74.6% | 0.026 | 90% |
| Stacked ensemble | 0.5146 | 0.1718 | 74.3% | 0.017 | 91% |
| LightGBM (23 features) | 0.5148 | 0.1716 | 74.4% | 0.022 | 74% |
| Logistic regression (23 features) | 0.5153 | 0.1719 | 74.2% | 0.017 | 63% |
| M4 current blend | 0.5159 | 0.1724 | 74.4% | 0.016 | - |
| M1 Elo (standard) | 0.5191 | 0.1734 | 74.2% | 0.017 | 3% |
| Glicko + BO5 | 0.5386 | 0.1794 | 73.0% | 0.042 | 0% |

## Picking champions (39 Slams, 20,000 sims each)

| Model | Avg. chance to champion | Log score | Favourite won | Champion in top 3 |
|---|---|---|---|---|
| Stacked ensemble | 34.0% | 1.445 | 20.0 | 34.0 |
| M4 current blend | 34.0% | 1.450 | 20.0 | 34.0 |
| Glicko + BO5 | 29.9% | 1.906 | 13.0 | 32.0 |

## What the models lean on

LightGBM gain importance (top 10): edge_diff 21%, l_m3 20%, l_glicko 18%, logn_a 6%, l_m2 6%, logn_b 6%, elo_diff 5%, rd_b 4%, rd_a 4%, elo_s_diff 2%

Logistic regression standardised coefficients (top 10): elo_diff -0.81, l_m3 +0.71, l_glicko +0.59, elo_s_diff +0.58, rd_a -0.25, rd_b +0.24, form10_diff -0.14, l_m2 +0.11, rust_b +0.08, games_in_event_b +0.07

Stacker coefficients: l_m3 +0.86, l_m2 +0.84, games_in_event_b +0.23, games_in_event_a -0.20, rust_b +0.16, rust_a -0.12, form52_diff +0.04, h2h +0.03, form10_diff -0.01, l_glicko -0.01
