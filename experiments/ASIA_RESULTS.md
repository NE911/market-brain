# Results: Asian opening gaps as model input (protocol: ASIA_PROTOCOL.md, SHA-256 3468059a08a4ba16...)

Nifty 50 / Sensex, 5-point threshold, forecast 08:45 IST, walk-forward 2017-2026, same engine and seed.

| Arm | Dev 2017-22 accuracy | Dev log loss | Check 2023+ accuracy | Check log loss |
|---|---|---|---|---|
| Nifty OFF | 60.2% | 0.809 | 58.0% | 0.789 |
| Nifty ON  | **66.9%** (+6.7) | 0.778 (better) | **60.1%** (+2.1) | 0.778 (better) |
| Nifty placebo (yesterday's Asian gaps) | 59.7% (-0.5) | 0.809 | 58.6% | 0.790 |
| Sensex OFF | 59.5% | 0.718 | 58.0% | 0.716 |
| Sensex ON  | **67.3%** (+7.8) | 0.680 (better) | **59.7%** (+1.6) | 0.709 (better) |

Decision rule (dev >= +1.0 point on both, log loss not worse): PASSED. Placebo shows no gain: PASSED.
Data check: Asian opens are genuine in every year (open = close on < 1% of days; gap vs day-move
correlation 0.3-0.8 and stable), so no stale-price artefact.
Adopted 20 Dec 2026 for all pre-open forecasts (USE_ASIA in brain/lab/backtest.py).

Reading: the gain is real but smaller since 2023 (+1.6 to +2.1 points) than in 2017-22 (+7), so expect
roughly +2 points going forward, not +7. Open-to-close (intraday) trading is re-tested in the strategy test.
