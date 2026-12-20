# Pre-registered protocol: robustness round (written before any run)

**Model under test:** ladder variant D. That is the price + global feature groups, forecast at
pre-open (08:45 IST), next-session close-to-close direction, using `config_real.json` settings.

**Question:** does D's accuracy of about 59.6% (2017–26) depend on incidental choices, or is it stable?

**Runs (one factor changed at a time from the base: seed 7, retrain every 21, expanding window,
full ensemble):**

| ID | Change |
|---|---|
| R1, R2 | seed 11, seed 23 |
| R3, R4 | retrain every 10, every 42 sessions |
| R5 | rolling 750-session training window instead of expanding |
| R6 | logistic regression only |
| R7 | gradient boosting only |
| P1–P3 | placebo: D trained on shuffled labels (seeds 101, 202, 303) |

**Metrics:**
- Direction accuracy vs always-up, for full, dev (2017–22) and confirm (2023–26)
- Open-to-close accuracy (tradeability)
- For the base model: moving-block bootstrap (block 20 sessions, 2,000 resamples, seed 1) giving
  95% confidence intervals for accuracy and for the edge over always-up

**Pass criteria (fixed now):**
- every R-run beats always-up on full and on confirm
- R-run accuracies (full) span no more than 3 percentage points
- the bootstrap 95% CI of the edge excludes 0
- every placebo has full accuracy within 2 points of always-up, or below it

All runs are logged in the ledger and all results are reported.
