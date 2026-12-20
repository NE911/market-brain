"""Market-structure event calendar for Indian markets.

Rule changes alter what derivatives / calendar features *mean*. They are fed to
the Brain as known, dated events rather than left for regime detection to guess.
Entries marked verified=False should be checked against the exchange / SEBI
circulars before relying on them.
"""
from __future__ import annotations

import pandas as pd

STRUCTURE_EVENTS = [
    # date, short name, description, verified
    ("2021-09-01", "peak_margin_100", "Peak-margin framework fully phased in (100%)", False),
    ("2023-01-27", "t_plus_1", "T+1 settlement completed for all equities", False),
    ("2023-07-03", "gift_nifty", "SGX Nifty migrates to GIFT Nifty (overnight signal series break)", False),
    ("2024-07-08", "udiff_bhavcopy", "NSE derivatives bhavcopy moves to UDiFF format", False),
    ("2024-10-01", "stt_fo_hike", "STT on F&O increased", False),
    ("2024-11-20", "fo_rationalisation", "SEBI: index contract value Rs15-20 lakh; one weekly-expiry "
                                          "benchmark per exchange (BankNifty weeklies end)", True),
    ("2025-09-01", "nse_tuesday_expiry", "NSE equity derivatives expiry moves Thursday -> Tuesday", True),
]

TUESDAY_EXPIRY_FROM = pd.Timestamp("2025-09-01")


def structure_frame(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Point-in-time calendar features. Uses only the calendar date (no future rows)."""
    out = pd.DataFrame(index=index)
    for d, name, _, _ in STRUCTURE_EVENTS:
        out[f"era_{name}"] = (index >= pd.Timestamp(d)).astype(int)
    # weekly expiry weekday: Thu (3) before the switch, Tue (1) after
    target = pd.Series(3, index=index)
    target[index >= TUESDAY_EXPIRY_FROM] = 1
    wd = pd.Series(index.weekday, index=index)
    # calendar days to next expiry weekday (holidays ignored -> no peeking at future calendar)
    out["days_to_weekly_expiry"] = ((target - wd) % 7)
    out["is_expiry_day"] = (out["days_to_weekly_expiry"] == 0).astype(int)
    out["dow"] = wd
    return out


def events_table() -> pd.DataFrame:
    return pd.DataFrame(STRUCTURE_EVENTS, columns=["date", "event", "description", "verified"])


# ---------------------------------------------------------------------------
# Scheduled economic / political events (dates known IN ADVANCE -> no look-ahead).
# RBI = MPC decision day; FOMC = US decision day (statement ~23:30-00:30 IST).
# Compiled from RBI / Federal Reserve calendars; entries marked in SCHEDULE_NOTES should be verified.
# ---------------------------------------------------------------------------
SCHEDULED = {
    "rbi": ["2017-02-08", "2017-04-06", "2017-06-07", "2017-08-02", "2017-10-04", "2017-12-06",
            "2018-02-07", "2018-04-05", "2018-06-06", "2018-08-01", "2018-10-05", "2018-12-05",
            "2019-02-07", "2019-04-04", "2019-06-06", "2019-08-07", "2019-10-04", "2019-12-05",
            "2020-02-06", "2020-03-27", "2020-05-22", "2020-08-06", "2020-10-09", "2020-12-04",
            "2021-02-05", "2021-04-07", "2021-06-04", "2021-08-06", "2021-10-08", "2021-12-08",
            "2022-02-10", "2022-04-08", "2022-05-04", "2022-06-08", "2022-08-05", "2022-09-30", "2022-12-07",
            "2023-02-08", "2023-04-06", "2023-06-08", "2023-08-10", "2023-10-06", "2023-12-08",
            "2024-02-08", "2024-04-05", "2024-06-07", "2024-08-08", "2024-10-09", "2024-12-06",
            "2025-02-07", "2025-04-09", "2025-06-06", "2025-08-06", "2025-10-01", "2025-12-05",
            "2026-02-06", "2026-04-08", "2026-06-05", "2026-08-05", "2026-10-07", "2026-12-04", "2027-02-05"],
    "fomc": ["2017-02-01", "2017-03-15", "2017-05-03", "2017-06-14", "2017-07-26", "2017-09-20", "2017-11-01", "2017-12-13",
             "2018-01-31", "2018-03-21", "2018-05-02", "2018-06-13", "2018-08-01", "2018-09-26", "2018-11-08", "2018-12-19",
             "2019-01-30", "2019-03-20", "2019-05-01", "2019-06-19", "2019-07-31", "2019-09-18", "2019-10-30", "2019-12-11",
             "2020-01-29", "2020-03-03", "2020-03-15", "2020-04-29", "2020-06-10", "2020-07-29", "2020-09-16", "2020-11-05", "2020-12-16",
             "2021-01-27", "2021-03-17", "2021-04-28", "2021-06-16", "2021-07-28", "2021-09-22", "2021-11-03", "2021-12-15",
             "2022-01-26", "2022-03-16", "2022-05-04", "2022-06-15", "2022-07-27", "2022-09-21", "2022-11-02", "2022-12-14",
             "2023-02-01", "2023-03-22", "2023-05-03", "2023-06-14", "2023-07-26", "2023-09-20", "2023-11-01", "2023-12-13",
             "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12", "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
             "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
             "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-09",
             "2027-01-27"],
    "budget": ["2017-02-01", "2018-02-01", "2019-02-01", "2019-07-05", "2020-02-01", "2021-02-01", "2022-02-01",
               "2023-02-01", "2024-02-01", "2024-07-23", "2025-02-01", "2026-02-01", "2027-02-01"],
    # general-election result days, and the first session after exit polls
    "election": ["2019-05-23", "2024-06-04"],
    "exit_poll": ["2019-05-20", "2024-06-03"],
}
SCHEDULE_NOTES = ("FOMC 2021-2027 from federalreserve.gov calendar; RBI 2024-2027 checked against RBI schedules; "
                  "earlier RBI/FOMC dates compiled - verify before relying on them.")


def _next_bday(d: pd.Timestamp) -> pd.Timestamp:
    return d + pd.offsets.BDay(1)


def scheduled_event_features(index: pd.DatetimeIndex, prediction_time: str) -> pd.DataFrame:
    """Row t describes the session being forecast (next business day after t).

    after_close: forecast made after India's close on t for session t+1.
    pre_open:    forecast made ~08:45 IST on t+1; an FOMC decision on US date t is already known.
    Holidays are not looked up (no peeking at the future trading calendar).
    """
    out = pd.DataFrame(index=index)
    nxt = pd.DatetimeIndex([_next_bday(d) for d in index])
    for key in ("rbi", "budget", "election", "exit_poll"):
        days = pd.DatetimeIndex(pd.to_datetime(SCHEDULED[key]))
        out[f"evt_{key}_next_session"] = nxt.isin(days).astype(int)
        # calendar days from t to the next scheduled event (capped at 60)
        pos = days.searchsorted(index, side="right")
        dist = [(days[p] - t).days if p < len(days) else 60 for p, t in zip(pos, index)]
        out[f"evt_{key}_days_to"] = pd.Series(dist, index=index).clip(upper=60)
    fomc = pd.DatetimeIndex(pd.to_datetime(SCHEDULED["fomc"]))
    # US decision on calendar date in [t, next session): decided overnight before the forecast session
    hit = [((fomc >= t) & (fomc < n)).any() for t, n in zip(index, nxt)]
    if prediction_time == "pre_open":
        out["evt_fomc_overnight_known"] = pd.Series(hit, index=index).astype(int)
    else:
        out["evt_fomc_tonight_pending"] = pd.Series(hit, index=index).astype(int)
    out["evt_any_next_session"] = out.filter(like="_next_session").max(axis=1)
    return out


def upcoming_events(asof: pd.Timestamp, days: int = 10) -> list[tuple[str, str]]:
    """Scheduled events in the next `days` calendar days (for briefings; does not affect predictions)."""
    names = {"rbi": "RBI MPC decision", "fomc": "US Fed (FOMC) decision (known in India the next morning)",
             "budget": "Union Budget", "election": "General election results", "exit_poll": "First session after exit polls"}
    out = []
    for k, ds in SCHEDULED.items():
        for d in pd.to_datetime(ds):
            if asof < d <= asof + pd.Timedelta(days=days):
                out.append((d.date().isoformat(), names[k]))
    return sorted(out)
