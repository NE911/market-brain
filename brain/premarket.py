"""Before the bell: every market that trades before the Indian open, in time order (IST).

For the next Indian session S (forecast locked at 08:45 IST, market opens 09:15):
- Overnight closes: Europe (FTSE, DAX), US (S&P 500, Nasdaq, Dow, US VIX) and round-the-clock prices
  (Brent, gold, silver, copper, dollar index, US 10-year yield, rupee) - their latest session before S.
- Asia mornings: Australia (04:30-05:30 IST), Japan and Korea (05:30), Hong Kong and China (07:00) open
  on the day of S itself. Their opening gap is known before 08:45 and is shown when the data or a live quote has it.
- US index futures trade overnight (live only).

For each market it measures, over the last 10 years and with outcomes known only up to the forecast date:
how often Nifty (or the chosen index) closed up in session S after that market was up / down, and the
correlation. "Used in the forecast %" marks the inputs the tested model really uses; the rest are extra
reasoning (tested earlier and not adopted). The Asian opening gaps were adopted as model inputs on 20 Dec 2026.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

IST = ZoneInfo("Asia/Kolkata")
# key, label, region, file, live ticker, (tz, open, close) or None for round-the-clock, kind, used_in_model
MARKETS = [
    ("ftse", "UK (FTSE 100)", "Europe", "ftse.csv", "^FTSE", ("Europe/London", "08:00", "16:30"), "overnight", False),
    ("dax", "Germany (DAX)", "Europe", "dax.csv", "^GDAXI", ("Europe/Berlin", "09:00", "17:30"), "overnight", False),
    ("spx", "US (S&P 500)", "US", "sp500.csv", "^GSPC", ("America/New_York", "09:30", "16:00"), "overnight", True),
    ("nasdaq", "US tech (Nasdaq)", "US", "nasdaq.csv", "^IXIC", ("America/New_York", "09:30", "16:00"), "overnight", False),
    ("dow", "US (Dow Jones)", "US", "dow.csv", "^DJI", ("America/New_York", "09:30", "16:00"), "overnight", False),
    ("usvix", "US fear gauge (VIX)", "US", "usvix.csv", "^VIX", ("America/New_York", "09:30", "16:15"), "overnight", False),
    ("crude", "Brent crude", "Commodities", "crude.csv", "BZ=F", None, "overnight", True),
    ("gold", "Gold", "Commodities", "gold.csv", "GC=F", None, "overnight", False),
    ("silver", "Silver", "Commodities", "silver.csv", "SI=F", None, "overnight", False),
    ("copper", "Copper", "Commodities", "copper.csv", "HG=F", None, "overnight", False),
    ("dxy", "US dollar index", "Currencies", "dxy.csv", "DX-Y.NYB", None, "overnight", True),
    ("us10y", "US 10-year yield", "Rates", "us10y.csv", "^TNX", None, "overnight", True),
    ("usdinr", "Rupee per dollar", "Currencies", "usdinr.csv", "INR=X", None, "overnight", True),
    ("esf", "US S&P futures (live)", "US", None, "ES=F", None, "live", False),
    ("nqf", "US Nasdaq futures (live)", "US", None, "NQ=F", None, "live", False),
    ("asx", "Australia (ASX 200)", "Asia", "axjo.csv", "^AXJO", ("Australia/Sydney", "10:00", "16:00"), "asia", False),
    ("nikkei", "Japan (Nikkei 225)", "Asia", "nikkei.csv", "^N225", ("Asia/Tokyo", "09:00", "15:30"), "asia", True),
    ("kospi", "Korea (KOSPI)", "Asia", "kospi.csv", "^KS11", ("Asia/Seoul", "09:00", "15:30"), "asia", True),
    ("hangseng", "Hong Kong (Hang Seng)", "Asia", "hangseng.csv", "^HSI", ("Asia/Hong_Kong", "09:30", "16:00"), "asia", True),
    ("shanghai", "China (Shanghai)", "Asia", "shanghai.csv", "000001.SS", ("Asia/Shanghai", "09:30", "15:00"), "asia", True),
]
INDIA_OPEN, LOCK = time(9, 15), time(8, 45)


def _ist(day: date, tz: str, hhmm: str) -> datetime:
    h, m = map(int, hhmm.split(":"))
    return datetime.combine(day, time(h, m), ZoneInfo(tz)).astimezone(IST)


def _load(key_dir: Path, f: str, ticker: str | None = None) -> pd.DataFrame | None:
    p = key_dir / f
    if not p.exists():
        p = next(Path("data_lab").glob(f"*/{f}"), None)
    if not p and ticker:
        from .lab.data import raw_path
        p = raw_path(ticker) if raw_path(ticker).exists() else None
    if not p:
        return None
    d = pd.read_csv(p, parse_dates=["date"]).set_index("date").sort_index()
    return d[[c for c in ("open", "close") if c in d]].astype(float)


def next_session(asof: pd.Timestamp) -> pd.Timestamp:
    d = asof + pd.Timedelta(days=1)
    while d.weekday() >= 5:
        d += pd.Timedelta(days=1)
    return d


def _move(key: str, a: float, b: float) -> float:
    return (b - a) if key == "us10y" else (b / a - 1)


def _fmt(key: str, x: float | None) -> str:
    if x is None or not np.isfinite(x):
        return "–"
    return f"{x * 100:+.0f} bp" if key == "us10y" else f"{x * 100:+.2f}%"


def build(key: str = "NIFTY50", asof: pd.Timestamp | None = None, live: dict | None = None,
          now: datetime | None = None, years: int = 10) -> dict:
    """`live`: optional {ticker: {"ltp": .., "prev_close": ..}} quotes fetched at forecast time."""
    kd = Path("data_lab") / key
    inst = pd.read_csv(kd / "instrument.csv", parse_dates=["date"]).set_index("date")["close"].astype(float).sort_index()
    asof = asof or inst.index[-1]
    S = next_session(asof)
    now = now or datetime.now(IST)
    india = np.log(inst / inst.shift(1))                  # return of session S (close S-1 -> close S), indexed by S
    start = asof - pd.DateOffset(years=years)
    rows = []
    for mk, label, region, f, tic, sess, kind, used in MARKETS:
        r = {"key": mk, "label": label, "region": region, "ticker": tic, "kind": kind, "used_in_model": used}
        # --- when it trades, in IST, relative to session S
        if sess and kind == "asia":
            o, c = _ist(S.date(), sess[0], sess[1]), _ist(S.date(), sess[0], sess[2])
            r["time_ist"] = o.strftime("%H:%M"); r["when"] = f"opens {o:%H:%M} IST on {S:%a %d %b}"
            r["sort"] = o.hour * 60 + o.minute
        elif sess:
            day = asof.date()
            c = _ist(day, sess[0], sess[2])
            r["time_ist"] = c.strftime("%H:%M"); r["when"] = f"closed {c:%a %H:%M} IST"
            r["sort"] = (c - datetime.combine(S.date(), time(0, 0), IST)).total_seconds() / 60
        else:
            r["time_ist"] = "24h"; r["when"] = "trades round the clock"; r["sort"] = 8 * 60 + (40 if kind != "live" else 41)
        d = _load(kd, f, tic) if f else None
        # --- latest move as the forecast sees it
        if d is not None and len(d) > 2:
            if kind == "asia":
                if S in d.index and "open" in d and np.isfinite(d.at[S, "open"]):
                    prev = d["close"][d.index < S].iloc[-1]
                    r["move"] = _move(mk, prev, d.at[S, "open"]); r["move_basis"] = f"opening gap {S:%d %b}"
                else:
                    last = d[d.index <= asof]
                    r["move"] = _move(mk, last["close"].iloc[-2], last["close"].iloc[-1])
                    r["move_basis"] = f"last close {last.index[-1]:%a %d %b}; this morning's gap shows after {r['time_ist']} IST"
                    r["not_signal"] = True          # the 10-year link is for the opening gap, not the old close
            else:
                last = d[d.index <= asof]
                if len(last) >= 2:
                    r["move"] = _move(mk, last["close"].iloc[-2], last["close"].iloc[-1])
                    r["move_basis"] = f"session {last.index[-1]:%a %d %b}"
                r["level"] = float(last["close"].iloc[-1])
        q = (live or {}).get(tic)
        if q and q.get("ltp") and q.get("prev_close"):
            qt = datetime.fromtimestamp(q["time"], IST) if q.get("time") else None
            if kind == "asia" and sess:
                opened = _ist(S.date(), sess[0], sess[1])
                fresh = qt is not None and qt >= opened
            else:
                fresh = True
            if fresh:
                r.pop("not_signal", None)
                r["live_move"] = _move(mk, q["prev_close"], q["ltp"]); r["live_level"] = q["ltp"]
                r["move"] = r["live_move"]
                r["move_basis"] = ("live, since its open" if kind == "asia" else "live now" if kind == "live" else "latest") + \
                                  (f" ({qt:%H:%M} IST)" if qt else "")
        r["move_text"] = _fmt(mk, r.get("move"))
        # --- 10-year link to the Indian session S
        if d is not None and len(d) > 300:
            if kind == "asia" and "open" in d:
                x = (d["open"] / d["close"].shift(1) - 1) if mk != "us10y" else d["open"] - d["close"].shift(1)
                x = x.reindex(india.index)                        # Asian gap on the same calendar day as S
                x.name = "x"
            else:
                mv = (d["close"].diff() if mk == "us10y" else d["close"].pct_change())
                tmp = pd.DataFrame({"t": india.index})
                src = mv.dropna().rename("x").reset_index().rename(columns={"date": "md"})
                al = pd.merge_asof(tmp, src, left_on="t", right_on="md", allow_exact_matches=False)
                x = pd.Series(al["x"].to_numpy(), index=india.index, name="x")
            h = pd.concat([x, india.rename("y")], axis=1).loc[start:asof].dropna()
            if len(h) >= 250:
                thr = h["x"].abs().median() * 0.5
                upd, dnd = h[h["x"] > thr], h[h["x"] < -thr]
                r["corr"] = float(h["x"].corr(h["y"]))
                r["india_up_when_up"] = float((upd["y"] > 0).mean()) if len(upd) >= 30 else None
                r["india_up_when_down"] = float((dnd["y"] > 0).mean()) if len(dnd) >= 30 else None
                r["same_direction"] = float((np.sign(h["x"]) == np.sign(h["y"])).mean())
                r["days"] = int(len(h))
                r["flat_below"] = float(thr)
        if r.get("move") is not None and r.get("flat_below") is not None and abs(r["move"]) < r["flat_below"]:
            r["flat"] = True                        # too small to count as a signal either way
        rows.append(r)
    rows.sort(key=lambda r: r["sort"])
    return {"asof": f"{asof:%Y-%m-%d}", "session": f"{S:%Y-%m-%d}", "session_label": f"{S:%a %d %b %Y}",
            "lock": "08:45 IST", "open": "09:15 IST", "markets": rows, "read": read(rows)}


def live_tickers() -> list[str]:
    return [m[4] for m in MARKETS]


def read(rows: list[dict]) -> dict:
    """Plain-words lean of the overnight and morning signals, weighted by each market's 10-year link."""
    score, ups, downs, top = 0.0, 0, 0, []
    for r in rows:
        m, c = r.get("move"), r.get("corr")
        if m is None or c is None or not np.isfinite(m) or r.get("not_signal") or r.get("flat"):
            continue
        z = np.sign(m) * np.sign(c) * abs(c)
        score += z
        if z > 0:
            ups += 1
        elif z < 0:
            downs += 1
        top.append((abs(c) * min(abs(m) / 0.01, 3), r))
    top = [r for _, r in sorted(top, key=lambda t: -t[0])[:3]]
    lean = "positive" if score > 0.15 else "negative" if score < -0.15 else "mixed"
    return {"lean": lean, "score": round(float(score), 3), "pointing_up": ups, "pointing_down": downs,
            "strongest": [{"label": r["label"], "move_text": r["move_text"], "corr": r.get("corr"),
                           "up_after": r.get("india_up_when_up") if (r.get("move") or 0) > 0 else r.get("india_up_when_down")} for r in top],
            "text": (f"Signals so far lean {lean}: {ups} market{'s' if ups != 1 else ''} point up for India and {downs} point down "
                     f"(tiny moves and Asian markets not yet open are left out), weighted by how closely each has tracked "
                     f"the Indian market over 10 years.")}
