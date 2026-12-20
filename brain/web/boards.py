"""Market boards for the app: which markets are in a bullish or bearish trend, which shares are going
against the market, and the detail behind a "Vs market" view. Research and paper testing only.

Trend rule (fixed, simple, the same for every market):
- Bullish: close above its 50-day average AND (close above its 20-day average or up over the last month).
- Bearish: close below its 50-day average AND (close below its 20-day average or down over the last month).
- Otherwise sideways.
For fear gauges, the dollar, yields and the rupee rate a rising trend is shown as "rising" with what it
usually means for Indian shares (from its 10-year link), not as bullish.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import premarket as PRE
from ..lab.data import raw_path

INDIA = [("NIFTY50", "^NSEI", "Nifty 50"), ("BSESENSEX", "^BSESN", "BSE Sensex"), ("NIFTYBANK", "^NSEBANK", "Nifty Bank"),
         (None, "^CNXIT", "Nifty IT"), (None, "^CNXPHARMA", "Nifty Pharma"), (None, "^CNXAUTO", "Nifty Auto"),
         (None, "^CNXFMCG", "Nifty FMCG"), (None, "^CNXMETAL", "Nifty Metal"), (None, "^CNXPSUBANK", "Nifty PSU Bank"),
         (None, "^INDIAVIX", "India VIX")]
RATE_LIKE = {"usvix", "dxy", "us10y", "usdinr", "indiavix"}


def _series(key: str | None, ticker: str | None, file: str | None = None) -> pd.Series | None:
    paths = []
    if key:
        paths.append(Path("data_lab") / key / "instrument.csv")
    if file:
        paths += [Path("data_lab") / "NIFTY50" / file] + list(Path("data_lab").glob(f"*/{file}"))[:1]
    if ticker:
        paths.append(raw_path(ticker))
    for p in paths:
        if p and p.exists():
            d = pd.read_csv(p, parse_dates=["date"]).dropna(subset=["close"]).drop_duplicates("date", keep="last")
            s = d.set_index("date")["close"].astype(float).sort_index()
            if len(s) > 60:
                return s
    return None


def _chg(s: pd.Series, days: int) -> float | None:
    ref = s[s.index <= s.index[-1] - pd.Timedelta(days=days)]
    return float(s.iloc[-1] / ref.iloc[-1] - 1) if len(ref) else None


def trend(s: pd.Series) -> dict:
    c = s.iloc[-1]
    m20, m50 = s.tail(20).mean(), s.tail(50).mean()
    m1 = _chg(s, 30) or 0.0
    if c > m50 and (c > m20 or m1 > 0):
        t = "bullish"
    elif c < m50 and (c < m20 or m1 < 0):
        t = "bearish"
    else:
        t = "sideways"
    return {"trend": t, "above_20d": bool(c > m20), "above_50d": bool(c > m50), "sma20": float(m20), "sma50": float(m50)}


def _row(label, region, s, key=None, corr=None, used=False, mkey=None) -> dict:
    t = trend(s)
    r = {"label": label, "region": region, "key": key, "mkey": mkey, "last": float(s.iloc[-1]), "date": f"{s.index[-1]:%Y-%m-%d}",
         "d1": float(s.iloc[-1] / s.iloc[-2] - 1), "w1": _chg(s, 7), "m1": _chg(s, 30), "m3": _chg(s, 91), "y1": _chg(s, 365),
         "spark": [round(float(x), 4) for x in s.tail(60).to_numpy()], **t, "corr": corr, "used_in_model": used}
    if mkey in RATE_LIKE:
        r["trend_word"] = {"bullish": "rising", "bearish": "falling", "sideways": "flat"}[t["trend"]]
        if corr is not None and t["trend"] != "sideways":
            good = (t["trend"] == "bullish") == (corr > 0)
            r["for_india"] = "supportive" if good else "a headwind"
    else:
        r["trend_word"] = t["trend"]
    return r


def board(latest: list[dict] | None = None) -> dict:
    """Every market we have data for, with its trend and the tool's call for Indian items."""
    pm = {}
    try:
        pm = {m["key"]: m for m in PRE.build("NIFTY50")["markets"]}
    except Exception:
        pass
    calls = {d["key"]: d for d in (latest or [])}
    rows = []
    for key, tic, label in INDIA:
        s = _series(key, tic)
        if s is None:
            continue
        r = _row(label, "India", s, key=key, mkey="indiavix" if tic == "^INDIAVIX" else None,
                 corr=-0.2 if tic == "^INDIAVIX" else None)
        d = calls.get(key)
        if d:
            r["call"] = d.get("mood"); r["p_up"] = d.get("p_up"); r["p_down"] = d.get("p_down")
        rows.append(r)
    for mk, label, region, f, tic, _sess, kind, used in PRE.MARKETS:
        if kind == "live" or not f:
            continue
        s = _series(None, tic, f)
        if s is None:
            continue
        rows.append(_row(label, region, s, corr=(pm.get(mk) or {}).get("corr"), used=used, mkey=mk))
    order = ["India", "Asia", "Europe", "US", "Commodities", "Currencies", "Rates"]
    rows.sort(key=lambda r: (order.index(r["region"]) if r["region"] in order else 99, r["label"]))
    groups = {g: [r for r in rows if r["trend"] == g and r.get("mkey") not in RATE_LIKE] for g in ("bullish", "bearish", "sideways")}
    return {"markets": rows, "bullish": [r["label"] for r in groups["bullish"]], "bearish": [r["label"] for r in groups["bearish"]],
            "sideways": [r["label"] for r in groups["sideways"]], "asof": max((r["date"] for r in rows), default=None)}


# ------------------------------------------------------------------------- shares going against the market
def _bench_for(d: dict) -> tuple[str, str, str]:
    return ("BSESENSEX", "^BSESN", "BSE Sensex") if d.get("exchange") == "BSE" else ("NIFTY50", "^NSEI", "Nifty 50")


def _stock_series(d: dict) -> pd.Series | None:
    return _series(d["key"], d.get("ticker"))


def vs_market(d: dict, latest: list[dict] | None = None) -> dict | None:
    """Detail for one share against its index: relative moves, beta, how often it goes the other way."""
    if d.get("kind") != "stock":
        return None
    s = _stock_series(d)
    bk, bt, bn = _bench_for(d)
    b = _series(bk, bt)
    if s is None or b is None:
        return None
    df = pd.concat([s.rename("s"), b.rename("b")], axis=1).dropna()
    r = df.pct_change().dropna()
    y1 = r[r.index > r.index[-1] - pd.Timedelta(days=365)]
    beta = float(y1["s"].cov(y1["b"]) / y1["b"].var()) if len(y1) > 60 else None
    corr = float(y1["s"].corr(y1["b"])) if len(y1) > 60 else None
    last60 = r.tail(60)
    big = last60[(last60["b"].abs() > 0.002)]
    opp = float((np.sign(big["s"]) != np.sign(big["b"])).mean()) if len(big) else None

    def rel(days):
        ss, bb = _chg(df["s"], days), _chg(df["b"], days)
        return None if ss is None or bb is None else {"stock": ss, "market": bb, "gap": ss - bb}
    periods = {"1 day": {"stock": float(r["s"].iloc[-1]), "market": float(r["b"].iloc[-1]), "gap": float(r["s"].iloc[-1] - r["b"].iloc[-1])},
               "1 week": rel(7), "1 month": rel(30), "3 months": rel(91), "1 year": rel(365)}
    h6 = df[df.index > df.index[-1] - pd.Timedelta(days=182)]
    reb = (h6 / h6.iloc[0] * 100).round(2)
    against = []
    for name, p in periods.items():
        if not p or name == "1 year":
            continue
        thr = {"1 day": 0.003, "1 week": 0.01, "1 month": 0.02, "3 months": 0.04}[name]
        if np.sign(p["stock"]) != np.sign(p["market"]) and abs(p["stock"]) > thr and abs(p["market"]) > thr / 2:
            against.append({"period": name, "stock": p["stock"], "market": p["market"],
                            "text": f"{'up' if p['stock'] > 0 else 'down'} {abs(p['stock']):.1%} while {bn} is "
                                    f"{'up' if p['market'] > 0 else 'down'} {abs(p['market']):.1%} ({name})"})
        elif abs(p["gap"]) > thr * 2.5 and np.sign(p["stock"]) == np.sign(p["market"]):
            against.append({"period": name, "stock": p["stock"], "market": p["market"], "kind": "gap",
                            "text": f"{'much stronger' if p['gap'] > 0 else 'much weaker'} than {bn}: {p['stock']:+.1%} vs {p['market']:+.1%} ({name})"})
    mk = next((x for x in (latest or []) if x.get("key") == bk), None)
    call_gap = None
    if mk and d.get("mood") in ("bullish", "bearish") and mk.get("mood") in ("bullish", "bearish") and d["mood"] != mk["mood"]:
        call_gap = f"The tool's call for {d['name']} is {d['mood']} while its call for {bn} is {mk['mood']}."
    days = [{"date": f"{i:%d %b}", "stock": float(v["s"]), "market": float(v["b"]),
             "against": bool(np.sign(v["s"]) != np.sign(v["b"]) and abs(v["b"]) > 0.002)} for i, v in r.tail(10).iloc[::-1].iterrows()]
    news = ((d.get("news") or {}).get("events")) or []
    return {"key": d["key"], "name": d["name"], "bench": bn, "bench_key": bk, "beta": beta, "corr": corr,
            "opposite_share_60": opp, "periods": periods, "against": against, "call_gap": call_gap,
            "stock_call": d.get("mood"), "market_call": (mk or {}).get("mood"),
            "series": {"dates": [f"{i:%Y-%m-%d}" for i in reb.index], "stock": reb["s"].tolist(), "market": reb["b"].tolist()},
            "last_days": days, "news_events": [e.get("name") for e in news][:5]}


def against_list(latest: list[dict]) -> list[dict]:
    out = []
    for d in latest:
        if d.get("kind") != "stock":
            continue
        try:
            v = vs_market(d, latest)
        except Exception:
            v = None
        if not v:
            continue
        flags = [a for a in v["against"] if "kind" not in a]
        if flags or v["call_gap"]:
            out.append({"key": v["key"], "name": v["name"], "bench": v["bench"], "flags": flags,
                        "others": [a for a in v["against"] if "kind" in a], "call_gap": v["call_gap"],
                        "beta": v["beta"], "opposite_share_60": v["opposite_share_60"], "id": d.get("key")})
        elif v["against"]:
            out.append({"key": v["key"], "name": v["name"], "bench": v["bench"], "flags": [], "others": v["against"],
                        "call_gap": None, "beta": v["beta"], "opposite_share_60": v["opposite_share_60"], "id": d.get("key")})
    out.sort(key=lambda x: (-len(x["flags"]) - (1 if x["call_gap"] else 0)))
    return out
