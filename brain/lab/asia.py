"""Asian opening gaps as a pre-open model input (adopted 20 Dec 2026, see experiments/ASIA_PROTOCOL.md).

For each Indian session row t the value is the opening gap (open / previous close - 1) of Nikkei 225,
KOSPI, Hang Seng and Shanghai on the NEXT Indian session's date - the morning the 08:45 IST forecast is
made. All four open by 07:00 IST. Pre-open forecasts only; never used after the close (it would be the future).
For the live row the next session is the next weekday; if the morning's Asian bars are not in the data yet
the value is 0 and the forecast notes that the Asian openings were not available.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

FILES = ["nikkei.csv", "kospi.csv", "hangseng.csv", "shanghai.csv"]


# NSE/BSE weekday trading holidays (from the exchange's published list); used only to name the coming session
NSE_HOLIDAYS = {pd.Timestamp(x) for x in ("2026-10-02", "2026-10-20", "2026-11-10", "2026-11-24", "2026-12-25")}


def _next_weekday(d: pd.Timestamp) -> pd.Timestamp:
    """The next Indian trading session after d (skips weekends and known NSE holidays)."""
    d = d + pd.Timedelta(days=1)
    while d.weekday() >= 5 or d.normalize() in NSE_HOLIDAYS:
        d += pd.Timedelta(days=1)
    return d


def build_gap_files(d_dir: Path | str) -> dict:
    d_dir = Path(d_dir)
    ip = d_dir / "instrument.csv"
    if not ip.exists() or not all((d_dir / f).exists() for f in FILES):
        return {"ok": False, "reason": "Asian index files missing"}
    ind = pd.read_csv(ip, parse_dates=["date"])["date"].sort_values().reset_index(drop=True)
    nxt = ind.shift(-1)
    nxt.iloc[-1] = _next_weekday(ind.iloc[-1])                    # live row: this coming morning
    G = {}
    for f in FILES:
        a = pd.read_csv(d_dir / f, parse_dates=["date"]).drop_duplicates("date", keep="last").set_index("date").sort_index()
        G[f] = (a["open"] / a["close"].shift(1) - 1).where(lambda x: x.abs() < 0.15)
    G = pd.DataFrame(G)
    mean = G.mean(axis=1, skipna=True)
    v = mean.reindex(nxt.values).fillna(0.0).to_numpy()
    h = G["hangseng.csv"].reindex(nxt.values).fillna(0.0).to_numpy()
    pd.DataFrame({"date": ind, "close": v}).to_csv(d_dir / "asia_gap.csv", index=False)
    pd.DataFrame({"date": ind, "close": h}).to_csv(d_dir / "asia_gap_hsi.csv", index=False)
    live_has = bool(G.index.isin([nxt.iloc[-1]]).any())
    return {"ok": True, "live_session": f"{nxt.iloc[-1]:%Y-%m-%d}", "live_available": live_has,
            "live_gap": float(v[-1]), "live_hsi": float(h[-1])}
