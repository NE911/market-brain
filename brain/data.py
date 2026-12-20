"""Data layer: point-in-time loading, alignment and a synthetic market generator.

Rule enforced here: a value at row t must have been *published* before the
prediction time of day t. Series that are released later (US close, FII/DII
evening release) are shifted by ``lag_days`` trading rows.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import BrainConfig

_ALIASES = {
    "date": ["date", "timestamp", "datetime", "index date"],
    "open": ["open", "open price", "open_price"],
    "high": ["high", "high price", "high_price"],
    "low": ["low", "low price", "low_price"],
    "close": ["close", "close price", "closing index value", "adj close", "price", "value", "ltp"],
    "volume": ["volume", "shares traded", "total traded quantity"],
    "fii_net": ["fii_net", "fii net", "fii/fpi net", "fpi_net"],
    "dii_net": ["dii_net", "dii net"],
}


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    lower = {c: c.strip().lower() for c in df.columns}
    df = df.rename(columns=lower)
    rename = {}
    for canon, names in _ALIASES.items():
        for n in names:
            if n in df.columns and canon not in rename.values():
                rename[n] = canon
                break
    return df.rename(columns=rename)


def read_series_csv(path: Path) -> pd.DataFrame:
    """Read an NSE / Yahoo / generic CSV into a date-indexed numeric frame."""
    df = _normalise_columns(pd.read_csv(path))
    if "date" not in df.columns:
        raise ValueError(f"{path}: no date column found ({list(df.columns)})")
    # ISO (2024-01-31) must never be read day-first; NSE downloads use 31-Jan-2024 or 31-01-2024.
    raw = df["date"].astype(str).str.strip()
    iso = raw.str.match(r"^\d{4}-\d{2}-\d{2}")
    parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    if iso.any():
        parsed[iso] = pd.to_datetime(raw[iso].str[:10], format="%Y-%m-%d", errors="coerce")
    if (~iso).any():
        try:
            parsed[~iso] = pd.to_datetime(raw[~iso], dayfirst=True, errors="coerce", format="mixed")
        except (TypeError, ValueError):     # pandas < 2.0 (e.g. on Android)
            parsed[~iso] = pd.to_datetime(raw[~iso], dayfirst=True, errors="coerce")
    df["date"] = parsed
    df = df.dropna(subset=["date"]).sort_values("date").drop_duplicates("date", keep="last")
    df = df.set_index("date")
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ""), errors="coerce")
    df.index = df.index.tz_localize(None).normalize()
    return df.select_dtypes("number")


def load_market(cfg: BrainConfig) -> tuple[pd.DataFrame, list[str]]:
    """Load the index plus optional series, aligned to the Indian trading calendar.

    Returns the frame and human-readable notes on what was found (for the
    DataAgent's trace).
    """
    d = Path(cfg.data_dir)
    idx = read_series_csv(d / cfg.index_file)
    need = {"open", "high", "low", "close"}
    if not need.issubset(idx.columns):
        raise ValueError(f"Index file needs columns {need}, found {list(idx.columns)}")
    idx = idx[[c for c in ["open", "high", "low", "close", "volume"] if c in idx.columns]]
    notes = [f"index: {len(idx)} rows {idx.index[0].date()} -> {idx.index[-1].date()}"]
    frame = idx.copy()
    for spec in cfg.extra_series:
        p = d / spec.file
        if not p.exists():
            if spec.required:
                raise FileNotFoundError(p)
            notes.append(f"{spec.name}: not provided (features skipped)")
            continue
        s = read_series_csv(p)
        cols = [c for c in s.columns if c in ("fii_net", "dii_net")] or ["close"]
        s = s[cols]
        s.columns = [f"{spec.name}_{c}" if c != "close" else spec.name for c in cols]
        # as-of alignment: last value published on or before each Indian trading day
        s = s.reindex(frame.index.union(s.index)).ffill().reindex(frame.index)
        lag = spec.lag_days
        if getattr(cfg, "prediction_time", "after_close") == "pre_open":
            lag = max(0, lag - 1)    # overnight releases (US close, FII/DII) are known before the open
        if lag:
            s = s.shift(lag)
        frame = frame.join(s)
        notes.append(f"{spec.name}: aligned, lag {lag} trading day(s) [{getattr(cfg, 'prediction_time', 'after_close')}]")
    gp = d / "gpr_daily.csv"
    if gp.exists():
        g = pd.read_csv(gp, parse_dates=["date"]).set_index("date").sort_index()
        # Point-in-time: the daily GPR file is published weekly (Mondays, US time) and covers data up
        # to that Monday. A value dated d is usable for a forecast built on row t only if the most
        # recent Monday <= t is on/after d. So row t sees data up to last_monday(t).
        last_monday = frame.index - pd.to_timedelta(frame.index.weekday, unit="D")
        if getattr(cfg, "prediction_time", "after_close") != "pre_open":
            # after the Indian close on a Monday, that Monday's US-time update is not out yet
            last_monday = last_monday.where(frame.index.weekday != 0, last_monday - pd.Timedelta(days=7))
        roll7 = g["gprd"].rolling(7, min_periods=3).mean()
        roll30 = g["gprd"].rolling(30, min_periods=10).mean()
        extra = pd.DataFrame({"gpr_7d": roll7, "gpr_30d": roll30,
                              "gpr_act_7d": g["gprd_act"].rolling(7, min_periods=3).mean(),
                              "gpr_threat_7d": g["gprd_threat"].rolling(7, min_periods=3).mean()})
        ex = extra.reindex(extra.index.union(last_monday.unique())).ffill().reindex(last_monday)
        ex.index = frame.index
        frame = frame.join(ex)
        notes.append("geopolitical risk (GPR daily): weekly-publication lag applied (data up to last Monday)")
    return frame, notes


# ---------------------------------------------------------------------------
# Synthetic market (for demos and tests ONLY - never mistake for real data)
# ---------------------------------------------------------------------------

def make_synthetic(out_dir: str | Path, start="2016-01-01", end="2026-12-10", seed: int = 11) -> Path:
    """Generate a regime-switching index with a small PLANTED, regime-dependent edge.

    Calm regime: mild momentum. Turbulent regime: mean reversion + fat tails.
    The edges are deliberately small so the demo resembles real-world difficulty.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)
    P = np.array([[0.985, 0.012, 0.003], [0.02, 0.97, 0.01], [0.01, 0.04, 0.95]])
    vol = np.array([0.007, 0.011, 0.024])
    drift = np.array([0.0006, 0.0001, -0.0008])
    state = np.zeros(n, dtype=int)
    for t in range(1, n):
        state[t] = rng.choice(3, p=P[state[t - 1]])
    spx_ret = rng.standard_t(5, n) * 0.009 * (1 + state * 0.5) / 1.3
    ret = np.zeros(n)
    for t in range(1, n):
        s = state[t]
        trend5 = ret[max(0, t - 5):t].mean() if t > 1 else 0.0
        # planted, regime-dependent edge: momentum when calm, mean reversion when turbulent
        mom = (0.10 * ret[t - 1] + 0.35 * trend5) if s == 0 else (-0.15 * ret[t - 1] if s == 2 else 0.2 * trend5)
        glob = 0.25 * spx_ret[t - 1]                 # India reacts to the prior US session (not knowable at t's close)
        ret[t] = drift[s] + mom + glob + vol[s] * rng.standard_t(6) / 1.22
    close = 7500 * np.exp(np.cumsum(ret))
    gap = rng.normal(0, 0.002, n) + 0.3 * ret      # part of the day's move happens at the open
    open_ = np.r_[close[0], close[:-1]] * np.exp(gap)
    hi = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, vol[state] * 0.6)))
    lo = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, vol[state] * 0.6)))
    volu = (2e8 * (1 + state) * np.exp(rng.normal(0, 0.25, n))).astype(int)
    realized = pd.Series(ret).rolling(10, min_periods=1).std().fillna(0.01).to_numpy()
    vix = 100 * np.sqrt(252) * (0.6 * realized + 0.4 * vol[state]) * np.exp(rng.normal(0, 0.05, n))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def save(name, df):
        df.index.name = "date"
        df.to_csv(out / name)

    save("nifty50.csv", pd.DataFrame({"open": open_, "high": hi, "low": lo, "close": close,
                                      "volume": volu}, index=dates).round(2))
    save("india_vix.csv", pd.DataFrame({"close": vix.round(2)}, index=dates))
    save("sp500.csv", pd.DataFrame({"close": (2000 * np.exp(np.cumsum(spx_ret))).round(2)}, index=dates))
    crude = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    save("crude.csv", pd.DataFrame({"close": crude.round(2)}, index=dates))
    usdinr = 66 * np.exp(np.cumsum(rng.normal(0.00006, 0.003, n) - 0.1 * ret))
    save("usdinr.csv", pd.DataFrame({"close": usdinr.round(4)}, index=dates))
    fii = rng.normal(0, 1500, n) + 40000 * ret          # flows chase same-day returns
    save("fii_dii.csv", pd.DataFrame({"fii_net": fii.round(1), "dii_net": (-0.6 * fii + rng.normal(0, 800, n)).round(1)},
                                     index=dates))
    (out / "SYNTHETIC_DATA_README.txt").write_text(
        "These files are SYNTHETIC. They exist only to demonstrate and test the pipeline.\n"
        "Replace them with real NSE / RBI / global data before drawing any conclusion.\n")
    return out
