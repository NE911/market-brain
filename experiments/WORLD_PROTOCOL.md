# Pre-registered test: do world markets add skill? (written before running)

Question: does adding the "world" feature group (Asia, Europe and US averages, US VIX, gold, copper,
copper/gold) to the Prediction Lab model improve next-session direction for Nifty 50 and Sensex
(5-point threshold, forecast at 08:45 IST)?

Design
- Same engine, same data, same seed; only the feature group differs (world ON vs OFF).
- Decision made on the development years 2017-2022 ONLY:
  adopt world features if development direction accuracy improves by >= 1.0 point on BOTH instruments
  AND log loss does not get worse on either.
- Then report 2023 onwards once, as a check. No re-tuning after seeing 2023+.
- Timing: Asia (same-day close, before the Indian close) lag 0; Europe/US/VIX/metals lag 1 after the
  close, 0 at 08:45 IST pre-open (last night's close is known).
