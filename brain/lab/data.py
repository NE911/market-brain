"""Lab data: download (on your own PC), bundle import, corporate-action adjustment, per-symbol data folders.

Raw files live in data_lab/_raw/<TICKER>.csv (date, open, high, low, close, adjclose, volume).
Each instrument gets data_lab/<KEY>/ laid out the way BrainConfig expects.
"""
from __future__ import annotations

import json
import re
import shutil
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .symbols import Instrument

LAB = Path("data_lab")
RAW = LAB / "_raw"
GLOBAL = {"sp500.csv": "^GSPC", "us10y.csv": "^TNX", "crude.csv": "BZ=F", "usdinr.csv": "INR=X", "dxy.csv": "DX-Y.NYB",
          "india_vix.csv": "^INDIAVIX"}
from ..world import WORLD as _WORLD
GLOBAL.update({f: t for (t, f, _lag, _reg, _lab) in _WORLD.values()})
BUNDLE_NAMES = {"nifty50": "^NSEI", "sensex": "^BSESN", "banknifty": "^NSEBANK", "india_vix": "^INDIAVIX",
                "tmpv_ns": "TMPV.NS", "tmpv_bo": "TMPV.BO", "tmcv_ns": "TMCV.NS", "reliance_ns": "RELIANCE.NS",
                "sp500": "^GSPC", "us10y": "^TNX", "crude": "BZ=F", "usdinr": "INR=X", "dxy": "DX-Y.NYB"}


def _safe(ticker: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", ticker)


def raw_path(ticker: str) -> Path:
    return RAW / f"{_safe(ticker)}.csv"


def yahoo_download(ticker: str, start: str = "2015-01-01") -> pd.DataFrame:
    """Daily OHLC from Yahoo's chart API. Works on a normal PC with internet access."""
    p1 = int(pd.Timestamp(start).timestamp()); p2 = int(time.time()) + 86400
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(ticker)}"
           f"?period1={p1}&period2={p2}&interval=1d&events=div,split")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        res = json.load(resp)["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    adj = (res["indicators"].get("adjclose") or [{}])[0].get("adjclose") or q["close"]
    off = res["meta"].get("gmtoffset", 0)
    df = pd.DataFrame({"date": pd.to_datetime(np.array(res["timestamp"]) + off, unit="s").normalize(),
                       "open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"],
                       "adjclose": adj, "volume": q.get("volume")})
    return df.dropna(subset=["close"]).drop_duplicates("date", keep="last")


def fetch(tickers: list[str], start="2015-01-01", verbose=True) -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    out = {}
    for t in tickers:
        try:
            df = yahoo_download(t, start)
            df.to_csv(raw_path(t), index=False)
            out[t] = f"{len(df)} rows to {df['date'].iloc[-1].date()}"
        except Exception as e:  # keep going; report
            out[t] = f"FAILED: {e}"
        if verbose:
            print(f"  {t:<12} {out[t]}")
    return out


def import_bundle(path: str) -> dict:
    """Split a browser-made bundle ('### name.csv' sections) into raw files."""
    RAW.mkdir(parents=True, exist_ok=True)
    txt = Path(path).read_text()
    parts = re.split(r"^### (\S+)\n", txt, flags=re.M)[1:]
    out = {}
    for name, body in zip(parts[::2], parts[1::2]):
        stem = name.replace(".csv", "")
        ticker = BUNDLE_NAMES.get(stem, stem.upper())
        df = pd.read_csv(pd.io.common.StringIO(body)).drop_duplicates("date", keep="last")
        df.to_csv(raw_path(ticker), index=False)
        out[ticker] = len(df)
    return out


def adjust_corporate_actions(df: pd.DataFrame, inst: Instrument, bench: pd.DataFrame | None) -> tuple[pd.DataFrame, list[str]]:
    """Put pre-event prices on the post-event basis so a demerger/split is not mistaken for a crash.

    Factor = open on the event day / previous close (the exchange's price-discovery open), applied to
    all earlier OHLC. Also flags unexplained overnight gaps > 20% when the benchmark moved < 5%.
    """
    df = df.copy().set_index("date")
    notes = []
    events = [(pd.Timestamp(d), why) for d, why in inst.corporate_actions]
    if inst.kind == "stock":
        gap = np.log(df["open"] / df["close"].shift(1))
        bgap = None
        if bench is not None:
            b = bench.set_index("date")["close"].reindex(df.index).ffill()
            bgap = np.log(b / b.shift(1))
        for d in gap.index[gap.abs() > 0.20]:
            if bgap is not None and abs(bgap.get(d, 0)) > 0.05:
                continue
            if not any(abs((d - e).days) <= 3 for e, _ in events):
                events.append((d, f"unexplained overnight gap of {gap[d]:+.0%} (auto-detected; check for a split/bonus/demerger)"))
    for d, why in sorted(events):
        if d not in df.index:
            nxt = df.index[df.index >= d]
            if not len(nxt):
                continue
            d = nxt[0]
        i = df.index.get_loc(d)
        if i == 0:
            continue
        factor = df["open"].iloc[i] / df["close"].iloc[i - 1]
        if 0.98 < factor < 1.02:   # Yahoo already adjusted the history
            notes.append(f"{d.date()}: {why} - history already adjusted by the data source")
            continue
        for c in ("open", "high", "low", "close"):
            df.iloc[:i, df.columns.get_loc(c)] *= factor
        notes.append(f"{d.date()}: {why} - earlier prices multiplied by {factor:.4f}")
    return df.reset_index(), notes


def _ist_now():
    from datetime import datetime, timedelta, timezone
    return datetime.now(timezone(timedelta(hours=5, minutes=30)))


def _complete_only(df: pd.DataFrame) -> pd.DataFrame:
    """Drop today's Indian bar while the session is still running (before 15:45 IST): a part-day bar
    would leak the morning's moves into a forecast and isn't a real close."""
    now = _ist_now()
    if now.hour * 60 + now.minute < 15 * 60 + 45:
        df = df[df["date"].dt.date != now.date()]
    return df


def prepare(inst: Instrument) -> tuple[Path, list[str]]:
    """Build data_lab/<KEY>/ with instrument.csv, bench.csv and the global files."""
    src = raw_path(inst.ticker)
    if not src.exists():
        raise FileNotFoundError(f"No data for {inst.ticker}. Run: python -m brain lab fetch \"{inst.name}\" "
                                f"(on a PC with internet), or import a bundle.")
    d = LAB / inst.key; d.mkdir(parents=True, exist_ok=True)
    df = _complete_only(pd.read_csv(src, parse_dates=["date"]))
    bench = _complete_only(pd.read_csv(raw_path(inst.benchmark), parse_dates=["date"])) if inst.benchmark and raw_path(inst.benchmark).exists() else None
    df, notes = adjust_corporate_actions(df, inst, bench)
    df[["date", "open", "high", "low", "close", "volume"]].to_csv(d / "instrument.csv", index=False)
    if bench is not None:
        bench[["date", "close"]].to_csv(d / "bench.csv", index=False)
    for fname, t in GLOBAL.items():
        if raw_path(t).exists():
            shutil.copy(raw_path(t), d / fname)
    gpr = Path("data_real/gpr_daily.csv")
    if gpr.exists():
        shutil.copy(gpr, d / "gpr_daily.csv")
    if inst.note:
        notes.insert(0, inst.note)
    return d, notes
