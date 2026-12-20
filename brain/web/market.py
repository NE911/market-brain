"""Market information for the app (Kite / Angel One style): index ticker, watchlist quotes,
stock overview, returns, technicals and daily candles.

Data: free Yahoo Finance daily bars already on disk (data_lab/_raw). When the PC is online the app can
also ask for a live price (Yahoo's free chart API, may be delayed by a few minutes); if that fails the
last close is shown with its date. Research and paper testing only - there is no order placement.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from ..lab.data import raw_path
from ..lab.symbols import resolve

STRIP = [  # top ticker: India first, then the world
    ("^NSEI", "NIFTY 50", "NSE"), ("^BSESN", "SENSEX", "BSE"), ("^NSEBANK", "BANK NIFTY", "NSE"),
    ("^INDIAVIX", "INDIA VIX", "NSE"), ("^GSPC", "S&P 500", "US"), ("^IXIC", "NASDAQ", "US"),
    ("^N225", "NIKKEI", "JP"), ("^HSI", "HANG SENG", "HK"), ("GC=F", "GOLD", "COMEX"),
    ("BZ=F", "BRENT", "ICE"), ("INR=X", "USD/INR", "FX"),
]


def _load(ticker: str, key: str | None = None) -> pd.DataFrame | None:
    """Prefer the corporate-action-adjusted copy the Lab prepared; else the raw download."""
    p = Path("data_lab") / key / "instrument.csv" if key else None
    if p is None or not p.exists():
        p = raw_path(ticker)
    if not p.exists():
        return None
    df = pd.read_csv(p, parse_dates=["date"]).dropna(subset=["close"]).sort_values("date")
    return df.drop_duplicates("date", keep="last").reset_index(drop=True)


def _rsi(c: pd.Series, n: int = 14) -> float:
    d = c.diff(); up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return float(100 - 100 / (1 + rs.iloc[-1])) if len(c) > n else float("nan")


def _f(x):
    try:
        x = float(x)
        return None if not np.isfinite(x) else x
    except Exception:
        return None


def quote_from_df(df: pd.DataFrame) -> dict:
    c = df["close"]; last = df.iloc[-1]; prev = float(c.iloc[-2]) if len(c) > 1 else float("nan")
    yr = df[df["date"] > df["date"].iloc[-1] - pd.DateOffset(years=1)]

    def ret(days):
        ref = df[df["date"] <= df["date"].iloc[-1] - pd.Timedelta(days=days)]
        return _f(c.iloc[-1] / ref["close"].iloc[-1] - 1) if len(ref) else None
    vol = df["volume"] if "volume" in df else pd.Series(dtype=float)
    sma = {n: _f(c.rolling(n).mean().iloc[-1]) for n in (20, 50, 200)}
    return {
        "date": last["date"].date().isoformat(), "ltp": _f(last["close"]), "prev_close": _f(prev),
        "change": _f(last["close"] - prev), "pct": _f(last["close"] / prev - 1),
        "open": _f(last.get("open")), "high": _f(last.get("high")), "low": _f(last.get("low")),
        "volume": _f(last.get("volume")) if len(vol) else None,
        "avg_volume_20": _f(vol.tail(20).mean()) if len(vol) else None,
        "high_52w": _f(yr["high"].max() if "high" in yr else yr["close"].max()),
        "low_52w": _f(yr["low"].min() if "low" in yr else yr["close"].min()),
        "returns": {"1W": ret(7), "1M": ret(30), "3M": ret(91), "6M": ret(182), "1Y": ret(365), "3Y": ret(365 * 3), "5Y": ret(365 * 5)},
        "sma": sma, "rsi14": _f(_rsi(c)),
        "spark": [round(float(x), 2) for x in c.tail(30)],
        "live": False,
    }


def technical_view(q: dict) -> dict:
    ltp = q["ltp"]; s = q["sma"]; above = {k: (ltp > v) if v else None for k, v in s.items()}
    n_up = sum(1 for v in above.values() if v)
    trend = "Uptrend" if n_up == 3 else "Downtrend" if n_up == 0 else "Mixed"
    rsi = q.get("rsi14")
    rsi_txt = None if rsi is None else ("Overbought (>70)" if rsi > 70 else "Oversold (<30)" if rsi < 30 else "Neutral (30–70)")
    pos52 = None
    if q.get("high_52w") and q.get("low_52w") and q["high_52w"] > q["low_52w"]:
        pos52 = (ltp - q["low_52w"]) / (q["high_52w"] - q["low_52w"])
    return {"above_sma": above, "trend": trend, "rsi_text": rsi_txt, "pos_52w": pos52}


_LIVE: dict[str, tuple[float, dict]] = {}


def live_quote(ticker: str, timeout: float = 6.0) -> dict | None:
    """Latest price from Yahoo's free chart API (may be a few minutes delayed). Cached 60 s."""
    hit = _LIVE.get(ticker)
    if hit and time.time() - hit[0] < (60 if hit[1] else 300):     # offline: don't retry for 5 minutes
        return hit[1]
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(ticker)}?range=1d&interval=5m"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            res = json.load(r)["chart"]["result"][0]
        m = res["meta"]; q = res["indicators"]["quote"][0]
        price, prev = m.get("regularMarketPrice"), m.get("chartPreviousClose") or m.get("previousClose")
        ts = m.get("regularMarketTime")
        candles = [{"t": int(t + m.get("gmtoffset", 0)), "o": o, "h": h, "l": l, "c": c, "v": v or 0}
                   for t, o, h, l, c, v in zip(res.get("timestamp") or [], q["open"], q["high"], q["low"], q["close"], q.get("volume") or [])
                   if c is not None]
        out = {"ltp": price, "prev_close": prev, "change": (price - prev) if price and prev else None,
               "pct": (price / prev - 1) if price and prev else None, "time": ts, "live": True,
               "day_high": m.get("regularMarketDayHigh"), "day_low": m.get("regularMarketDayLow"), "intraday": candles}
        _LIVE[ticker] = (time.time(), out)
        return out
    except Exception:
        _LIVE[ticker] = (time.time(), None)
        return None


def _settings() -> dict:
    from .server import load_settings
    return load_settings()


def apply_live(row: dict, q: dict | None) -> dict:
    """Overlay a live quote (from feeds.FEEDS) on a close-based row."""
    if not q or not q.get("ltp"):
        row["live"] = False
        row["source"] = f"Close {row.get('date', '')}"
        return row
    prev = q.get("prev_close") or row.get("prev_close") or (row["ltp"] - (row.get("change") or 0))
    row.update({"ltp": q["ltp"], "change": q["ltp"] - prev if prev else None, "pct": (q["ltp"] / prev - 1) if prev else None,
                "live": True, "source": q.get("source"), "age_sec": q.get("age_sec"), "stale": q.get("stale", False),
                "mismatch": q.get("mismatch"), "live_time": q.get("time")})
    if q.get("high"):
        row["high"] = q["high"]
    if q.get("low"):
        row["low"] = q["low"]
    return row


def strip(live: bool = False) -> list[dict]:
    rows = []
    for t, label, ex in STRIP:
        df = _load(t)
        if df is None or len(df) < 2:
            continue
        q = quote_from_df(df)
        rows.append({"ticker": t, "label": label, "exchange": ex, "ltp": q["ltp"], "change": q["change"], "pct": q["pct"],
                     "prev_close": q["prev_close"], "date": q["date"], "spark": q["spark"], "live": False})
    if live:
        from .feeds import FEEDS
        lq = FEEDS.quotes([r["ticker"] for r in rows], _settings())
        rows = [apply_live(r, lq.get(r["ticker"])) for r in rows]
    return rows


def instrument_info(query: str, exchange: str = "NSE", live: bool = False) -> dict | None:
    inst = resolve(query, exchange)
    df = _load(inst.ticker, inst.key)
    if df is None or len(df) < 30:
        return None
    q = quote_from_df(df)
    q.update({"key": inst.key, "ticker": inst.ticker, "name": inst.name, "exchange": inst.exchange, "kind": inst.kind,
              "technical": technical_view(q), "note": inst.note,
              "source": "Yahoo Finance daily data" + (" (prices before corporate actions adjusted)" if inst.corporate_actions else "")})
    if live:
        from .feeds import FEEDS
        apply_live(q, FEEDS.quotes([inst.ticker], _settings()).get(inst.ticker))
    return q


def candles(query: str, exchange: str = "NSE", rng: str = "6M") -> dict | None:
    inst = resolve(query, exchange)
    if rng == "1D":
        lq = live_quote(inst.ticker)
        if lq and lq["intraday"]:
            return {"interval": "5m", "candles": lq["intraday"], "live": True}
        rng = "1M"           # offline: fall back to daily bars
    df = _load(inst.ticker, inst.key)
    if df is None:
        return None
    days = {"1W": 7, "1M": 31, "3M": 92, "6M": 183, "1Y": 366, "3Y": 3 * 366, "5Y": 5 * 366, "MAX": 40 * 366}.get(rng, 183)
    d = df[df["date"] > df["date"].iloc[-1] - pd.Timedelta(days=days)]
    if rng in ("3Y", "5Y", "MAX"):          # weekly bars keep long charts readable
        d = d.set_index("date").resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last",
                                                         **({"volume": "sum"} if "volume" in d else {})}).dropna(subset=["close"]).reset_index()
    rows = [{"t": int(r.date.timestamp()), "o": _f(r.open), "h": _f(r.high), "l": _f(r.low), "c": _f(r.close),
             "v": _f(getattr(r, "volume", 0)) or 0} for r in d.itertuples()]
    return {"interval": "1w" if rng in ("3Y", "5Y", "MAX") else "1d", "candles": rows, "live": False, "range": rng}


def movers(items: list[dict]) -> dict:
    rows = [i for i in items if i and i.get("pct") is not None]
    g = sorted(rows, key=lambda r: -r["pct"])
    return {"gainers": [r for r in g if r["pct"] > 0][:5], "losers": [r for r in reversed(g) if r["pct"] < 0][:5]}
