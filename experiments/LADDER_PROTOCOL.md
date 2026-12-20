# Pre-registered protocol: incremental-value ladder (A–F)

Written and hashed into the ledger **before** any ladder run. Nothing below may be changed after
results are seen. Any deviation must be reported as a deviation.

## Question
Does each information source add predictive value for the next Nifty 50 session that the market
has not already priced in, measured on unseen data and after costs?

## Variants (fixed)
| ID | Feature groups | Question |
|---|---|---|
| A | price (5 features: 1/5/20-day return, distance to 50-day SMA, 20-day realised vol) | Baseline |
| B | A + technical + volatility + calendar | Do technical features add value? |
| C | A + derivatives (India VIX) + flows | Does institutional/derivatives information add value? (FII/DII flows unavailable, so VIX only) |
| D | A + global (S&P 500, US 10Y, Brent, USD/INR, DXY) | Do external factors add value? |
| E | A + psychology + events + geopolitics | Do sentiment/news proxies add value? |
| F | All of the above | Does the complete model beat A? |
| P | F trained on randomly shuffled labels (seed 12345) | Placebo: must NOT beat the base rate; if it does, the pipeline leaks |

Each variant runs at two forecast times:
- **after_close:** forecast made after the Indian close on day t, traded at that close, earning the
  close-to-close return of t+1.
- **pre_open:** forecast made at about 08:45 IST on t+1, traded at the open, earning the
  open-to-close return of t+1. Close-to-close direction is also reported, labelled as not tradeable.

A, B and C use no lagged external data, so they are identical at both times. They are run once.

## Fixed settings (no tuning)
Everything is taken from `config_real.json` and the `BrainConfig` defaults as they stand at hashing
time:
- Experts: logistic, GBM, forest, analogue, base-rate
- Retraining every 21 sessions, expanding window, minimum 250 training rows, embargo 2
- 3-class labels, sideways k = 0.25, signal threshold min_edge = 0.08
- Seed 7; horizon 1 session

## Periods (fixed)
Development 2017-02 to 2022-12, confirmation 2023-01 to 2026-12, and full. All variants are
reported for all periods. **No variant is selected using the confirmation period.** Note: the
confirmation period was already viewed in earlier experiments (C/E/F/G), so it is not pristine.

## Metrics (fixed)
- **Primary:** Brier score of P(up | up or down) vs the base-rate model, paired with A
  (difference t-test), Holm-corrected across B–F within each forecast time.
- **Secondary:**
  - directional accuracy vs always-up
  - McNemar test vs A
  - strategy after 5 and 10 bps costs per unit of position change, using the model's own
    BULLISH/BEARISH/flat signal on the tradeable return for its forecast time: CAGR, Sharpe,
    maximum drawdown, compared with holding the same tradeable return
  - accuracy by year and by regime

## Leakage and bias controls
1. All unit tests (truncation invariance, future-perturbation invariance, pre-open alignment,
   GPR publication lag, ledger tamper detection) must pass before the runs. Results are logged.
2. Placebo P must show no edge (Brier t-stat vs base rate > −2 and accuracy within 2 points of always-up).
3. Data files are hashed and recorded.
4. Every run is logged in the tamper-evident ledger, and all results are reported, including failures.
