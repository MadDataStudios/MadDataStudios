# Methods

## Ratings
- **Elo** (538-style K = 250/(n+5)^0.4, surface-blended) as the transparent baseline.
- **Glicko-1** for rating uncertainty.
- **Gradient boosting (LightGBM)** on rating, form, rust and workload features.
- **Stacking**: logistic regression over the above, chosen on held-out seasons.

## Simulation
Monte Carlo over the real bracket or season structure, 20k–50k runs, seeded for reproducibility.

## Evaluation
Always on seasons the model never saw: log loss, Brier score, calibration curves, and bootstrap comparisons against a simple baseline. Live forecasts are logged in `/predictions` before events.
