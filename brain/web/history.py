"""Prediction history: every forecast vs what the market did, with a reason for each result.

Each session gets reason codes worked out from data, in two kinds:
- known BEFORE the forecast (how sure the tool was, what Asian openings said, the trend state);
- seen only AFTER (opening gap, intraday reversal, a shock-sized move, India VIX jump, oil or rupee
  swings, Europe's afternoon, Asian markets turning after their open, geopolitical-risk spikes).
They are "likely reasons" read off measured market moves, not a claim about the one true cause.
For every period the record is compared with the 80% goal, and when it falls short the summary
says why: what share of misses came with each reason, and which kinds of call come nearest 80%.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..lab.explain import mood_of
from .scorecard import _stem

GOAL = 0.80

# code: (kind, text). kind: plus = helped, minus = hurt, info = context
REASONS = {
    "conf_hi": ("plus", "The tool leaned clearly one way (65%+ of the up/down chance on one side)"),
    "conf_lo": ("minus", "A close call: up and down chances were nearly even"),
    "asia_with": ("plus", "Asian markets opened the same way as the call"),
    "asia_against": ("minus", "Asian markets opened against the call"),
    "trend_with": ("plus", "The market was in a steady trend and it carried on"),
    "gap_held": ("plus", "Opened in the called direction and held it to the close"),
    "gap_reversed": ("minus", "Opened in the called direction, then reversed during the day"),
    "gap_against": ("minus", "Opened against the call and never recovered"),
    "recovered": ("plus", "Opened the wrong way but turned round during the day"),
    "shock": ("minus", "An unusually big move (over twice the normal daily size), a surprise day"),
    "tiny": ("info", "The market barely moved, so a few points decided the result"),
    "vix_up": ("minus", "Fear rose: India VIX jumped 8%+"),
    "vix_down": ("info", "Fear eased: India VIX fell 8%+"),
    "oil": ("info", "Crude oil swung more than 2.5%"),
    "rupee": ("info", "The rupee moved sharply (over 0.5% against the dollar)"),
    "europe": ("info", "European markets moved strongly (over 1%) in the afternoon"),
    "asia_turn": ("minus", "Asian markets turned round after opening"),
    "unexplained": ("minus", "No clear outside cause in the data: an ordinary miss, the kind a coin-flip-like day produces"),
    "gpr": ("minus", "Geopolitical risk was very high (top 10% of days)"),
    "volatile": ("minus", "The market was in a nervous or sideways, choppy phase"),
    "against_trend": ("minus", "The call went against the market's main trend, and the trend won"),
}


def _series(key: str, name: str, col: str = "close") -> pd.Series | None:
    for k in (key, "NIFTY50"):
        p = Path("data_lab") / k / f"{name}.csv"
        if p.exists():
            df = pd.read_csv(p, parse_dates=["date"]).dropna(subset=[col])
            return df.set_index("date")[col].sort_index()
    return None


def _ohlc(key: str, name: str) -> pd.DataFrame | None:
    for k in (key, "NIFTY50"):
        p = Path("data_lab") / k / f"{name}.csv"
        if p.exists():
            return pd.read_csv(p, parse_dates=["date"]).set_index("date").sort_index()
    return None


def _chg(s: pd.Series | None, dates: pd.DatetimeIndex) -> np.ndarray:
    if s is None:
        return np.full(len(dates), np.nan)
    r = s.pct_change()
    r = r[~r.index.duplicated()]
    return r.reindex(dates).to_numpy()


def build_rows(d: dict, out_dir: str = "reports_lab") -> pd.DataFrame | None:
    pp = Path(out_dir) / f"{_stem(d)}_predictions.csv"
    if not pp.exists():
        return None
    df = pd.read_csv(pp, parse_dates=["date"])
    df = df[df["actual_points"].notna()].reset_index(drop=True)
    if df.empty:
        return None
    df["live"] = 0
    try:                                  # forecasts locked before the open in the live journals
        from ..lab.cycle import live_frame
        lf = live_frame()
        if len(lf):
            lf = lf[(lf["key"] == d["key"]) & (~lf["date"].isin(df["date"]))]
            if len(lf):
                df = pd.concat([df, lf.drop(columns=["key", "name", "kind", "session"]).assign(live=1)], ignore_index=True)
    except Exception:
        pass
    return enrich(df, d["key"])


def enrich(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Add the session date and the measured market context used for reasons."""
    df = df.sort_values("date").reset_index(drop=True)
    inst = _ohlc(key, "instrument")
    ses = inst.index
    i = ses.searchsorted(df["date"], side="right")
    df["session"] = [ses[j] if j < len(ses) else pd.NaT for j in i]
    df = df[df["session"].notna()].reset_index(drop=True)
    S = pd.DatetimeIndex(df["session"])
    o = inst["open"].reindex(S).to_numpy()
    df["gap"] = o / df["close"].to_numpy() - 1
    df["oc"] = inst["close"].reindex(S).to_numpy() / o - 1
    absmv = inst["close"].pct_change().abs().rolling(20).median().shift(1)
    df["normal"] = absmv.reindex(S).to_numpy()
    asia = _series(key, "asia_gap")
    df["asia"] = asia.reindex(df["date"]).to_numpy() if asia is not None else np.nan
    df["vix"] = _chg(_series(key, "india_vix"), S)
    df["crude"] = _chg(_series(key, "crude"), S)
    df["inr"] = _chg(_series(key, "usdinr"), S)
    df["dax"] = _chg(_series(key, "dax"), S)
    nk = _ohlc(key, "nikkei")
    df["asia_day"] = (nk["close"] / nk["open"] - 1).reindex(S).to_numpy() if nk is not None else np.nan
    g = _series(key, "gpr_daily", "gprd")
    if g is not None:
        pr = g.rolling(750, min_periods=200).apply(lambda x: (x[-1] >= x).mean(), raw=True)
        df["gpr"] = pr.reindex(df["date"], method="ffill").to_numpy()
    else:
        df["gpr"] = np.nan
    return df


def reasons_for(r) -> list[str]:
    up_call = r.p_up >= r.p_down
    sgn = 1 if up_call else -1
    act = r.actual_points
    right = bool(r.correct)
    conf = max(r.p_up, r.p_down) / max(1e-9, r.p_up + r.p_down)   # how one-sided the up/down lean was
    out = []
    if conf >= 0.65:
        out.append("conf_hi")
    elif conf < 0.55:
        out.append("conf_lo")
    if pd.notna(r.asia) and abs(r.asia) > 0.002:
        out.append("asia_with" if np.sign(r.asia) == sgn else "asia_against")
    if pd.notna(r.normal) and r.normal > 0 and abs(r.actual_pct) > 2 * r.normal:
        out.append("shock")
    elif pd.notna(r.normal) and abs(r.actual_pct) < 0.25 * r.normal:
        out.append("tiny")
    if pd.notna(r.gap) and pd.notna(r.oc) and abs(r.gap) > 0.001:
        gap_with = np.sign(r.gap) == sgn
        if gap_with and right:
            out.append("gap_held")
        elif gap_with and not right:
            out.append("gap_reversed")
        elif not gap_with and not right:
            out.append("gap_against")
        else:
            out.append("recovered")
    if pd.notna(r.vix):
        if r.vix > 0.08:
            out.append("vix_up")
        elif r.vix < -0.08:
            out.append("vix_down")
    if pd.notna(r.asia_day) and pd.notna(r.asia) and abs(r.asia_day) > 0.006 and np.sign(r.asia_day) != np.sign(r.asia) and np.sign(r.asia_day) != sgn:
        out.append("asia_turn")
    if pd.notna(r.dax) and abs(r.dax) > 0.01:
        out.append("europe")
    if pd.notna(r.crude) and abs(r.crude) > 0.025:
        out.append("oil")
    if pd.notna(r.inr) and abs(r.inr) > 0.005:
        out.append("rupee")
    if pd.notna(r.gpr) and r.gpr >= 0.9:
        out.append("gpr")
    reg = str(r.regime).lower()
    if right and (("uptrend" in reg and up_call) or ("downtrend" in reg and not up_call)):
        out.append("trend_with")
    if not right and ("high-vol" in reg or "range" in reg or "crash" in reg or "stress" in reg):
        out.append("volatile")
    if not right and (("uptrend" in reg and not up_call) or ("downtrend" in reg and up_call)):
        out.append("against_trend")
    # keep only reasons that fit the result: helpers for right calls, hurters for wrong ones, plus context
    keep = [c for c in out if REASONS[c][0] == "info" or (REASONS[c][0] == "plus") == right]
    return keep[:5] if (keep or right) else ["unexplained"]


def _acc(x: pd.Series) -> float | None:
    return float(x.mean()) if len(x) else None


def period_summary(df: pd.DataFrame, codes: list[list[str]], label: str) -> dict:
    n = len(df)
    acc = _acc(df["correct"].astype(bool))
    conf = df[["p_up", "p_down"]].max(axis=1)
    miss = ~df["correct"].astype(bool)
    miss_codes = [c for c, m in zip(codes, miss) if m]
    nm = len(miss_codes)
    why = []
    if nm:
        cnt = {}
        for cs in miss_codes:
            for c in set(cs):
                cnt[c] = cnt.get(c, 0) + 1
        for c, k in sorted(cnt.items(), key=lambda t: -t[1])[:6]:
            why.append({"code": c, "share": k / nm})
    hit = []
    hit_codes = [c for c, m in zip(codes, miss) if not m]
    if hit_codes:
        cnt = {}
        for cs in hit_codes:
            for c in set(cs):
                if REASONS[c][0] == "plus":
                    cnt[c] = cnt.get(c, 0) + 1
        for c, k in sorted(cnt.items(), key=lambda t: -t[1])[:4]:
            hit.append({"code": c, "share": k / len(hit_codes)})
    bands = []
    for lo, hi, t in [(0.0, 0.55, "Under 55% sure"), (0.55, 0.65, "55–65% sure"), (0.65, 0.75, "65–75% sure"), (0.75, 1.01, "75%+ sure")]:
        m = (conf >= lo) & (conf < hi)
        if m.sum():
            bands.append({"band": t, "n": int(m.sum()), "acc": float(df.loc[m, "correct"].mean())})
    best = max((b for b in bands if b["n"] >= 15), key=lambda b: b["acc"], default=None)
    return {"label": label, "n": n, "right": int(df["correct"].sum()), "acc": acc, "goal": GOAL,
            "meets_goal": bool(acc is not None and acc >= GOAL), "miss_reasons": why, "hit_reasons": hit, "by_confidence": bands,
            "best": best, "up_days": float((df["actual_points"] > 0).mean()) if n else None}


def build(d: dict) -> dict | None:
    df = build_rows(d)
    if df is None:
        return None
    codes = [reasons_for(r) for r in df.itertuples()]
    unit = "₹" if d.get("kind") == "stock" else ""
    rows = []
    for r, cs in zip(df.itertuples(), codes):
        rows.append([f"{r.session:%Y-%m-%d}", round(float(r.p_up), 3), round(float(r.p_down), 3),
                     mood_of(float(r.p_up), float(r.p_down), str(r.signal)),
                     round(float(r.expected_points), 2) if pd.notna(r.expected_points) else None,
                     round(float(r.actual_points), 2), round(float(r.actual_pct) * 100, 3), int(bool(r.correct)), cs, int(getattr(r, "live", 0) or 0)])
    last = df["session"].max()
    lv = df[df.get("live", 0) == 1] if "live" in df else df.iloc[0:0]
    periods = []
    for lbl, m in [("Last 20 sessions", df.index >= len(df) - 20), ("Last 60 sessions", df.index >= len(df) - 60),
                   ("Last 12 months", df["session"] > last - pd.Timedelta(days=365)),
                   ("Since 2023", df["session"] >= "2023-01-01"), ("All 10 years", np.ones(len(df), bool))]:
        sub = df[m]
        periods.append(period_summary(sub, [c for c, k in zip(codes, m) if k], lbl))
    if len(lv):
        periods.insert(0, period_summary(lv, [c for c, k in zip(codes, (df["live"] == 1).to_numpy()) if k], "Live (locked before the open)"))
    years = []
    for y, sub in df.groupby(df["session"].dt.year):
        years.append({"year": int(y), "n": len(sub), "acc": float(sub["correct"].mean())})
    return {"key": d["key"], "name": d["name"], "kind": d.get("kind"), "threshold": d.get("threshold"),
            "timing": d.get("timing"), "unit": unit, "goal": GOAL,
            "cols": ["session", "p_up", "p_down", "mood", "expected", "actual", "actual_pct", "right", "reasons", "live"],
            "rows": rows[::-1], "periods": periods, "years": years}


def index(latest: list[dict]) -> list[dict]:
    out = []
    for d in latest:
        h = build(d)
        if not h:
            continue
        p = {x["label"]: x for x in h["periods"]}
        out.append({"key": d["key"], "name": d["name"], "kind": d.get("kind"), "threshold": d.get("threshold"),
                    "acc60": p["Last 60 sessions"]["acc"], "acc12m": p["Last 12 months"]["acc"],
                    "acc_all": p["All 10 years"]["acc"], "n": p["All 10 years"]["n"]})
    return out


def reasons_json() -> dict:
    return {k: {"kind": v[0], "text": v[1]} for k, v in REASONS.items()}
