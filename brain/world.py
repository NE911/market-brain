"""World markets: which overseas markets the forecast can see, when, and what they usually mean for India.

Timing (forecast for the next Indian session):
- Asia (Japan, Hong Kong, China, Korea) closes before the Indian close on the same day -> usable on that
  day in both modes (lag 0).
- Europe, US, US VIX, gold, silver, copper close after the Indian close -> after-close forecasts use the
  previous session (lag 1); pre-open forecasts (08:45 IST) already know last night's close (lag 0).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# name -> (Yahoo ticker, file, lag_days for after-close, region, label)
WORLD = {
    "nikkei": ("^N225", "nikkei.csv", 0, "Asia", "Japan (Nikkei 225)"),
    "hangseng": ("^HSI", "hangseng.csv", 0, "Asia", "Hong Kong (Hang Seng)"),
    "shanghai": ("000001.SS", "shanghai.csv", 0, "Asia", "China (Shanghai)"),
    "kospi": ("^KS11", "kospi.csv", 0, "Asia", "Korea (KOSPI)"),
    "ftse": ("^FTSE", "ftse.csv", 1, "Europe", "UK (FTSE 100)"),
    "dax": ("^GDAXI", "dax.csv", 1, "Europe", "Germany (DAX)"),
    "nasdaq": ("^IXIC", "nasdaq.csv", 1, "US", "US tech (Nasdaq)"),
    "dow": ("^DJI", "dow.csv", 1, "US", "US (Dow Jones)"),
    "usvix": ("^VIX", "usvix.csv", 1, "US fear", "US fear gauge (VIX)"),
    "gold": ("GC=F", "gold.csv", 1, "Commodities", "Gold"),
    "silver": ("SI=F", "silver.csv", 1, "Commodities", "Silver"),
    "copper": ("HG=F", "copper.csv", 1, "Commodities", "Copper"),
}
# already in the base data (kept here so the world panel can show them too)
BASE = {
    "spx": ("^GSPC", "sp500.csv", 1, "US", "US (S&P 500)"),
    "crude": ("BZ=F", "crude.csv", 1, "Commodities", "Brent crude"),
    "dxy": ("DX-Y.NYB", "dxy.csv", 1, "Currencies", "US dollar index"),
    "usdinr": ("INR=X", "usdinr.csv", 0, "Currencies", "Rupee per dollar"),
    "us10y": ("^TNX", "us10y.csv", 1, "Rates", "US 10-year yield"),
}
ALL = {**BASE, **WORLD}
REGION_ORDER = ["Asia", "Europe", "US", "US fear", "Commodities", "Currencies", "Rates"]


def world_features(m: pd.DataFrame, add) -> None:
    """Compact cross-region features (few, to avoid over-fitting): regional average moves,
    US fear gauge, metals. Values are already lagged by the data layer."""
    def ret(k):
        return np.log(m[k] / m[k].shift(1)) if k in m else None
    for region, keys in (("asia", ["nikkei", "hangseng", "shanghai", "kospi"]), ("europe", ["ftse", "dax"]),
                         ("us", ["spx", "nasdaq", "dow"])):
        rs = [ret(k) for k in keys if k in m]
        if rs:
            avg = pd.concat(rs, axis=1).mean(axis=1)
            add("world", f"w_{region}_ret_1", avg)
            add("world", f"w_{region}_ret_5", avg.rolling(5).sum())
    if "usvix" in m:
        add("world", "w_usvix_chg_1", np.log(m["usvix"] / m["usvix"].shift(1)))
        add("world", "w_usvix_level", m["usvix"] / 100)
    for k in ("gold", "copper"):
        r = ret(k)
        if r is not None:
            add("world", f"w_{k}_ret_1", r)
    if "copper" in m and "gold" in m:
        add("world", "w_copper_gold_20", np.log(m["copper"] / m["gold"]).diff(20))


def world_panel(m: pd.DataFrame, target_close: pd.Series, asof: pd.Timestamp, lookback_years: int = 10) -> dict:
    """What each overseas market did (as known at forecast time) and how the Indian instrument
    usually behaved the next session after similar moves. Uses only data up to `asof`."""
    nxt = np.log(target_close.shift(-1) / target_close)       # next-session return of the instrument
    hist_end = asof                                           # outcomes known up to asof (last row has none)
    start = asof - pd.DateOffset(years=lookback_years)
    rows = []
    for key, (tic, _f, _lag, region, label) in ALL.items():
        if key not in m:
            continue
        s = m[key]
        mv = (s.diff() if key == "us10y" else np.log(s / s.shift(1)))
        today = mv.get(asof, np.nan)
        if not np.isfinite(today):
            continue
        h = pd.concat([mv, nxt], axis=1, keys=["x", "y"]).loc[start:hist_end].dropna()
        if len(h) < 250:
            continue
        corr = float(h["x"].corr(h["y"]))
        # days with a move in the same direction and at least as big as half of today's
        thr = abs(today) * 0.5
        same = h[(np.sign(h["x"]) == np.sign(today)) & (h["x"].abs() >= thr)] if today != 0 else h.iloc[0:0]
        up_share = float((same["y"] > 0).mean()) if len(same) >= 20 else None
        level = float(s.get(asof, np.nan))
        rows.append({"key": key, "label": label, "region": region, "move": float(today),
                     "move_text": (f"{today * 100:+.2f} bp" if key == "us10y" else f"{(np.exp(today) - 1) * 100:+.2f}%"),
                     "level": level, "corr": corr, "similar_days": int(len(same)), "india_up_after": up_share})
    # strongest links first, then plain-language lines
    rows.sort(key=lambda r: (REGION_ORDER.index(r["region"]) if r["region"] in REGION_ORDER else 99, -abs(r["corr"])))
    lines = []
    for r in sorted(rows, key=lambda r: -abs(r["corr"]) * abs(r["move"]))[:4]:
        if r["india_up_after"] is None:
            continue
        side = "rose" if r["move"] > 0 else "fell"
        if r["key"] == "usvix":
            side = "jumped (more fear)" if r["move"] > 0 else "eased (less fear)"
        if r["key"] == "usdinr":
            side = "rose (rupee weaker)" if r["move"] > 0 else "fell (rupee stronger)"
        lines.append(f"{r['label']} {side} {r['move_text'].lstrip('+-')}; after {r['similar_days']} similar days in the past "
                     f"10 years, the next session went up {r['india_up_after']:.0%} of the time "
                     f"(link strength {r['corr']:+.2f}).")
    regions = {}
    for r in rows:
        regions.setdefault(r["region"], []).append(r["move"])
    summary = {k: float(np.mean(v)) for k, v in regions.items() if k in ("Asia", "Europe", "US")}
    return {"markets": rows, "lines": lines, "regions": summary}
