# Pre-registered test: do Asian opening moves add skill? (written 20 Dec 2026, before running)

Question: does adding the Asian opening gap on the forecast day improve next-session direction for
Nifty 50 and Sensex (5-point threshold, forecast at 08:45 IST)?

Inputs added (group "asia", pre-open forecasts only):
- asiagap: average opening gap (open on the forecast day / previous close - 1) of Nikkei 225, KOSPI,
  Hang Seng and Shanghai. All four open by 07:00 IST, before the 08:45 forecast. Markets closed that
  day are left out of the average; if none opened, 0.
- asiagaphsi: Hang Seng's opening gap alone (the strongest 10-year link, +0.37).
Leakage guard: the value for forecast row t is the gap on the NEXT Indian session's calendar date,
which is exactly the morning the forecast is made. Not used for after-close forecasts.

Design
- Same engine, data, seed and settings; only the "asia" group differs (OFF vs ON). Both arms re-run now.
- Decision on 2017-2022 ONLY: adopt if development direction accuracy improves by >= 1.0 point on BOTH
  instruments AND development log loss does not get worse on either (same bar as WORLD_PROTOCOL.md).
- Then report 2023 onwards once as a check. No re-tuning after seeing 2023+.
- Caveat stated in advance: Asian openings partly repeat the US close the model already sees, so the
  added value may be smaller than the raw link suggests.

Addendum (added after the first results, before running it): because the development gain was large
(+6.7 / +7.8 points), a placebo arm is added for Nifty: the same two inputs filled with the Asian gap of
the row's OWN date (already known a day earlier). It must show no meaningful gain (< +1 point on dev);
otherwise the result is treated as an artefact and not adopted.
