# Result: world markets ON vs OFF (protocol in WORLD_PROTOCOL.md)

Nifty 50 and Sensex, 5-point threshold, forecast at 08:45 IST, 10-year walk-forward, no look-ahead.

| | Dev 2017-22 accuracy | Check 2023+ accuracy | Dev log loss | Check log loss |
|---|---|---|---|---|
| Nifty, world OFF | 60.2% | 58.0% | 0.809 | 0.789 |
| Nifty, world ON  | 60.7% (+0.5) | 59.4% (+1.4) | 0.804 | 0.783 |
| Sensex, world OFF | 59.5% | 58.0% | 0.718 | 0.716 |
| Sensex, world ON  | 60.9% (+1.4) | 58.5% (+0.5) | 0.712 | 0.710 |

Decision rule (fixed before running): adopt only if development accuracy improves by >= 1.0 point on BOTH.
Nifty improved by 0.5 point on development, so the rule says **do not adopt** as a model input.

Reading: the direction is consistent (all accuracy and log-loss numbers are slightly better with world
markets) but the gain is small, about +0.5 to +1.4 points, and most of the information is already in
the S&P 500, crude, dollar and rupee inputs the model has. World markets are therefore shown with each
forecast as reasoning ("what Asia, Europe and the US did, and what usually followed"), and can be
switched on as an experiment with `USE_WORLD = True` in brain/lab/backtest.py.
