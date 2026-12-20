"""Predicted vs actual: what the tool said for each session and how the market really did.

Two kinds of record, always labelled:
- "live": forecasts locked in the hash-chained journal before the market opened, scored after the close.
- "replayed": the 10-year walk-forward test. Each forecast was made only with data available before
  that session (the same model and timing), so it shows how the calls fared on real past days.
For each session: the call (bullish / bearish / no clear call) and its chances, the most likely move,
the 8-in-10 range, the actual close-to-close move, whether the direction was right, and whether the
close landed inside the range.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..lab.explain import mood_of


def _stem(d: dict) -> str:
    thr = str(d.get("threshold", "")).replace(" ", "").replace("%", "pct")
    return f"lab_{d['key']}_{thr}_{d.get('timing', 'pre_open')}"


def _sessions(key: str) -> pd.DatetimeIndex | None:
    p = Path("data_lab") / key / "instrument.csv"
    if not p.exists():
        return None
    return pd.DatetimeIndex(pd.read_csv(p, parse_dates=["date"])["date"]).sort_values()


def _f(x):
    try:
        x = float(x)
        return None if not math.isfinite(x) else x
    except Exception:
        return None


def replayed(d: dict, n: int = 60, out_dir: str = "reports_lab") -> dict | None:
    pp = Path(out_dir) / f"{_stem(d)}_predictions.csv"
    if not pp.exists():
        return None
    df = pd.read_csv(pp, parse_dates=["date"])
    df = df[df["actual_points"].notna()]
    if df.empty:
        return None
    ses = _sessions(d["key"])
    rows = []
    for _, r in df.tail(max(n, 250)).iterrows():
        close = float(r["close"])
        lo, hi = close * (math.exp(r["lo"]) - 1), close * (math.exp(r["hi"]) - 1)
        act = float(r["actual_points"])
        nxt = None
        if ses is not None:
            i = ses.searchsorted(r["date"], side="right")
            nxt = ses[i] if i < len(ses) else None
        mood = mood_of(float(r["p_up"]), float(r["p_down"]), str(r["signal"]))
        call = "up" if mood == "bullish" else "down" if mood == "bearish" else "none"
        right = None if call == "none" else bool((act > 0) == (call == "up"))
        rows.append({"made_after": f"{r['date']:%Y-%m-%d}", "session": f"{nxt:%Y-%m-%d}" if nxt is not None else None,
                     "mood": mood, "p_up": _f(r["p_up"]), "p_down": _f(r["p_down"]), "lean_right": bool(r["correct"]),
                     "expected": _f(r.get("expected_points")), "lo": lo, "hi": hi, "close": close,
                     "actual": act, "actual_pct": _f(r["actual_pct"]), "call_right": right,
                     "in_range": bool(lo <= act <= hi)})
    last = rows[-n:]

    def stats(rs):
        calls = [x for x in rs if x["call_right"] is not None]
        err = [abs(x["actual"] - x["expected"]) for x in rs if x["expected"] is not None]
        return {"sessions": len(rs), "calls": len(calls),
                "calls_right": (sum(x["call_right"] for x in calls) / len(calls)) if calls else None,
                "lean_right": sum(x["lean_right"] for x in rs) / len(rs) if rs else None,
                "in_range": sum(x["in_range"] for x in rs) / len(rs) if rs else None,
                "median_error": float(np.median(err)) if err else None,
                "up_days": sum(x["actual"] > 0 for x in rs) / len(rs) if rs else None}
    return {"key": d["key"], "name": d["name"], "kind": d.get("kind"), "threshold": d.get("threshold"),
            "rows": last[::-1], "last20": stats(rows[-20:]), "last60": stats(rows[-60:]), "last250": stats(rows[-250:])}


def live(d: dict, review: list[dict]) -> list[dict]:
    out = []
    for x in review:
        if x.get("key") != d["key"] or x.get("right") is None:
            continue
        pts = x["close"] * (math.exp(x["outcome_return"]) - 1) if x.get("close") and x.get("outcome_return") is not None else None
        out.append({"made_after": x.get("asof"), "session": x.get("realised_on"), "mood": x.get("mood"),
                    "p_up": x.get("p_up"), "p_down": x.get("p_down"), "actual": pts, "lean_right": x.get("right")})
    return out


def build(latest: list[dict], review: list[dict] | None = None) -> dict:
    items, yesterday = [], []
    for d in latest:
        r = replayed(d)
        if not r:
            continue
        r["live"] = live(d, review or [])
        items.append(r)
        y = r["rows"][0]
        yesterday.append({"key": d["key"], "name": d["name"], "kind": d.get("kind"), "session": y["session"],
                          "mood": y["mood"], "p_up": y["p_up"], "p_down": y["p_down"], "expected": y["expected"],
                          "actual": y["actual"], "actual_pct": y["actual_pct"], "call_right": y["call_right"],
                          "lean_right": y["lean_right"], "in_range": y["in_range"],
                          "hit60": r["last60"]["calls_right"], "lean60": r["last60"]["lean_right"]})
    calls = [y for y in yesterday if y["call_right"] is not None]
    return {"items": items, "yesterday": yesterday,
            "yesterday_summary": {"instruments": len(yesterday), "calls": len(calls),
                                  "right": sum(y["call_right"] for y in calls),
                                  "lean_right": sum(y["lean_right"] for y in yesterday),
                                  "in_range": sum(y["in_range"] for y in yesterday),
                                  "session": yesterday[0]["session"] if yesterday else None}}
