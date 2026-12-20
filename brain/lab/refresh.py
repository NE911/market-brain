"""Bring the raw price files up to date from a small browser-made JSON of recent Yahoo bars.

The tool's own PC download (`lab fetch`) is the normal way. Where only a browser can reach the data,
`fetch_js()` gives a script that a browser runs on query1.finance.yahoo.com; it returns JSON of the last
month of daily bars for every ticker on file, and `merge_json()` folds those bars into data_lab/_raw.
Existing history is kept; overlapping dates are replaced by the newer bars (Yahoo revises the last day).
A bar for today that is still trading is dropped unless `keep_today=True`.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from .data import RAW, raw_path


def _ticker_of(stem: str) -> str:
    if stem.startswith("_"):
        return "^" + stem[1:]
    if stem.endswith("_F"):
        return stem[:-2] + "=F"
    if stem.endswith("_X"):
        return stem[:-2] + "=X"
    return stem


def tickers() -> list[str]:
    return sorted(_ticker_of(p.stem) for p in Path(RAW).glob("*.csv"))


def fetch_js(rng: str = "5d") -> str:
    t = json.dumps(tickers())
    return (f"(async()=>{{const T={t};const out={{}};await Promise.all(T.map(async s=>{{try{{"
            f"const r=await fetch('/v8/finance/chart/'+encodeURIComponent(s)+'?range={rng}&interval=1d');"
            "const j=(await r.json()).chart.result[0];const q=j.indicators.quote[0];"
            "const a=(j.indicators.adjclose||[{}])[0].adjclose||q.close;"
            "const R=x=>(x||[]).slice(-3).map(v=>v==null?null:+v.toPrecision(7));"
            "out[s]={g:j.meta.gmtoffset,t:j.timestamp.slice(-3),o:R(q.open),h:R(q.high),l:R(q.low),c:R(q.close),"
            "a:a===q.close?0:R(a),v:(q.volume||[]).slice(-3),p:j.meta.currentTradingPeriod.regular.end}"
            "}catch(e){out[s]={err:String(e)}}}));return JSON.stringify(out)})()")


ASIA = {"^N225", "^KS11", "^HSI", "000001.SS", "^AXJO"}


def merge_json(payload: str | dict, keep_today: bool | set = False, now: datetime | None = None) -> dict:
    """keep_today: True, False, or a set of tickers whose still-open bar is kept (the Asian opens before 09:15 IST)."""
    data = json.loads(payload) if isinstance(payload, str) else payload
    now = now or datetime.now(timezone.utc)
    report = {}
    for tk, d in data.items():
        if "err" in d or not d.get("t"):
            report[tk] = f"skipped: {d.get('err', 'no bars')}"
            continue
        g = int(d.get("g") or 0)
        rows = []
        for i, ts in enumerate(d["t"]):
            c = d["c"][i]
            if c is None:
                continue
            day = (datetime.fromtimestamp(ts, timezone.utc) + timedelta(seconds=g)).date()
            rows.append({"date": day.isoformat(), "open": d["o"][i], "high": d["h"][i], "low": d["l"][i], "close": c,
                         "adjclose": (d["a"][i] if d.get("a") and d["a"][i] is not None else c),
                         "volume": (d["v"][i] if d.get("v") and i < len(d["v"]) else 0) or 0})
        if not rows:
            report[tk] = "skipped: empty"
            continue
        new = pd.DataFrame(rows)
        # drop a bar whose session has not closed yet (it would be a moving, partial day)
        end = d.get("p")
        keep = keep_today if isinstance(keep_today, bool) else tk in keep_today
        live_day = None
        if end and now.timestamp() < float(end):
            live_day = (now + timedelta(seconds=g)).date().isoformat()
            if not keep:
                new = new[new["date"] != live_day]
        p = raw_path(tk)
        if p.exists():
            old = pd.read_csv(p)
            old["date"] = old["date"].astype(str).str[:10]
            if live_day and not keep:                 # an earlier partial bar for a session still open
                old = old[old["date"] != live_day]
            df = pd.concat([old, new], ignore_index=True)
        else:
            df = new
        df = df.drop_duplicates("date", keep="last").sort_values("date")
        df.to_csv(p, index=False)
        report[tk] = f"to {df['date'].iloc[-1]} (+{len(new)} recent bars)"
    return report


def open_only(payload: str | dict) -> dict:
    """Today's opening prints (for the pre-open Asian gaps): {ticker: (date, open)} for sessions already open."""
    data = json.loads(payload) if isinstance(payload, str) else payload
    out = {}
    for tk, d in data.items():
        if "err" in d or not d.get("t"):
            continue
        g = int(d.get("g") or 0)
        ts = d["t"][-1]
        out[tk] = ((datetime.fromtimestamp(ts, timezone.utc) + timedelta(seconds=g)).date().isoformat(), d["o"][-1])
    return out
