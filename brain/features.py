"""Feature engineering. Every feature at row t uses data from rows <= t only.

tests/test_no_lookahead.py verifies this by truncating the data and checking
that historical feature rows do not change.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .events import scheduled_event_features, structure_frame


def _z(s: pd.Series, n: int) -> pd.Series:
    m = s.rolling(n, min_periods=n // 2).mean()
    sd = s.rolling(n, min_periods=n // 2).std()
    return (s - m) / sd.replace(0, np.nan)


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def ewma_vol(close: pd.Series, halflife: int = 20) -> pd.Series:
    r = np.log(close).diff()
    return np.sqrt((r ** 2).ewm(halflife=halflife, min_periods=20).mean())


def build_features(m: pd.DataFrame, groups: list[str], prediction_time: str = "after_close"
                   ) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    c, o, h, l = m["close"], m["open"], m["high"], m["low"]
    r = np.log(c).diff()
    F: dict[str, pd.Series] = {}
    G: dict[str, list[str]] = {g: [] for g in groups}

    def add(group, name, s):
        if group in G:
            F[name] = s
            G[group].append(name)

    # --- price only (minimal baseline for incremental-value tests) -----------
    add("price", "p_ret_1", r)
    add("price", "p_ret_5", np.log(c / c.shift(5)))
    add("price", "p_ret_20", np.log(c / c.shift(20)))
    add("price", "p_dist_sma_50", c / c.rolling(50).mean() - 1)
    add("price", "p_rv_20", r.rolling(20).std() * np.sqrt(252))

    # --- technical -----------------------------------------------------------
    for n in (1, 5, 10, 20, 60):
        add("technical", f"ret_{n}", np.log(c / c.shift(n)))
    for n in (20, 50, 200):
        add("technical", f"dist_sma_{n}", c / c.rolling(n).mean() - 1)
    add("technical", "rsi_14", _rsi(c) / 100)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    add("technical", "macd_hist", (macd - macd.ewm(span=9, adjust=False).mean()) / c)
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    add("technical", "boll_pctb", (c - (mid - 2 * sd)) / (4 * sd))
    add("technical", "gap", np.log(o / c.shift(1)))
    add("technical", "intraday", np.log(c / o))
    add("technical", "drawdown_252", c / c.rolling(252, min_periods=60).max() - 1)
    add("technical", "up_days_20", (r > 0).rolling(20).mean())
    if "volume" in m:
        add("technical", "volume_z", _z(np.log(m["volume"].replace(0, np.nan)), 60))

    # --- volatility ----------------------------------------------------------
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    add("volatility", "atr_pct", tr.rolling(14).mean() / c)
    for n in (10, 20, 60):
        add("volatility", f"rv_{n}", r.rolling(n).std() * np.sqrt(252))
    rv20 = r.rolling(20).std()
    add("volatility", "rv_ratio", r.rolling(5).std() / rv20)
    add("volatility", "vol_of_vol", rv20.rolling(60).std() / rv20.rolling(60).mean())
    add("volatility", "range_pct", np.log(h / l))
    if "vix" in m:   # India VIX = options-implied volatility -> derivatives / positioning information
        v = m["vix"]
        add("derivatives", "vix", v / 100)
        add("derivatives", "vix_chg_1", np.log(v / v.shift(1)))
        add("derivatives", "vix_chg_5", np.log(v / v.shift(5)))
        add("derivatives", "vix_z_60", _z(v, 60))
        add("derivatives", "vix_minus_rv", v / 100 - r.rolling(20).std() * np.sqrt(252))

    # --- global (already lagged by the data layer) ---------------------------
    for key in ("spx", "us10y", "crude", "usdinr", "dxy"):
        if key in m:
            s = m[key]
            if key == "us10y":
                add("global", f"{key}_chg_1", s.diff())
                add("global", f"{key}_chg_5", s.diff(5))
            else:
                add("global", f"{key}_ret_1", np.log(s / s.shift(1)))
                add("global", f"{key}_ret_5", np.log(s / s.shift(5)))
    if "spx" in m:
        add("global", "corr_spx_60", r.rolling(60).corr(np.log(m["spx"]).diff()))

    # --- world: Asia / Europe / US averages, US fear gauge, metals (already lagged) ----
    from .world import world_features
    world_features(m, add)

    # --- Asian opening gaps on the forecast day (pre-open only: all open by 07:00 IST) --------
    if prediction_time == "pre_open":
        for k in ("asiagap", "asiagaphsi"):
            if k in m:
                add("asia", k, m[k])

    # --- institutional flows -------------------------------------------------
    for key in ("fii_dii_fii_net", "fii_dii_dii_net"):
        if key in m:
            nm = key.replace("fii_dii_", "")
            add("flows", f"{nm}_z", _z(m[key], 60))
            add("flows", f"{nm}_5d_z", _z(m[key].rolling(5).sum(), 120))

    # --- psychology index (inferred from observable behaviour) ---------------
    if "psychology" in G:
        vix_like = m["vix"] if "vix" in m else r.rolling(20).std() * np.sqrt(252) * 100
        fear = _z(vix_like, 252).clip(-4, 4)
        greed = _z(np.log(c / c.shift(20)), 252).clip(-4, 4)
        confidence = _z((r > 0).rolling(20).mean(), 252).clip(-4, 4)
        panic = _z((-r).clip(lower=0) * (r.rolling(5).std() / rv20), 252).clip(-4, 4)
        signs = pd.concat([np.sign(F.get("ret_5", r.rolling(5).sum())),
                           np.sign(F.get("dist_sma_50", c / c.rolling(50).mean() - 1)),
                           np.sign(F.get("macd_hist", macd)),
                           np.sign(-_z(vix_like, 60))], axis=1)
        uncertainty = 1 - signs.mean(axis=1).abs()          # 1 = indicators disagree
        herd = r.rolling(20).apply(lambda x: abs(pd.Series(x).autocorr()) if len(x) > 2 else np.nan, raw=True)
        add("psychology", "psy_fear", fear)
        add("psychology", "psy_greed", greed)
        add("psychology", "psy_confidence", confidence)
        add("psychology", "psy_panic", panic)
        add("psychology", "psy_uncertainty", uncertainty)
        add("psychology", "psy_herd", herd)
        add("psychology", "psy_index", np.tanh((greed + confidence - fear - panic) / 4))

    # --- market (benchmark index) context, for individual stocks -------------
    if "bench" in m:
        b = m["bench"]; br = np.log(b).diff()
        add("market", "mkt_ret_1", br)
        add("market", "mkt_ret_5", np.log(b / b.shift(5)))
        add("market", "mkt_dist_sma_50", b / b.rolling(50).mean() - 1)
        add("market", "rel_strength_20", np.log(c / c.shift(20)) - np.log(b / b.shift(20)))
        add("market", "rel_strength_60", np.log(c / c.shift(60)) - np.log(b / b.shift(60)))
        cov = r.rolling(60).cov(br); var = br.rolling(60).var()
        add("market", "beta_60", cov / var)
        add("market", "corr_mkt_60", r.rolling(60).corr(br))

    # --- scheduled economic / political events -----------------------------
    if "events" in G:
        ev = scheduled_event_features(m.index, prediction_time)
        for col in ev.columns:
            add("events", col, ev[col])

    # --- geopolitics (Caldara-Iacoviello GPR, publication-lagged in data layer)
    if "gpr_7d" in m:
        add("geopolitics", "gpr_7d_z", _z(np.log(m["gpr_7d"]), 250))
        add("geopolitics", "gpr_shock", np.log(m["gpr_7d"] / m["gpr_30d"]))
        add("geopolitics", "gpr_act_share", m["gpr_act_7d"] / (m["gpr_act_7d"] + m["gpr_threat_7d"]))
        add("geopolitics", "gpr_threat_z", _z(np.log(m["gpr_threat_7d"]), 250))
        add("geopolitics", "gpr_x_vix", _z(np.log(m["gpr_7d"]), 250) * (_z(m["vix"], 60) if "vix" in m else 1))

    # --- calendar & market structure ----------------------------------------
    cal = structure_frame(m.index)
    for col in cal.columns:
        # era_* flags are step functions of time: as model inputs they act as time dummies and
        # invite spurious fits, so they live in the opt-in "structure" group.
        add("structure" if col.startswith("era_") else "calendar", col, cal[col])

    X = pd.DataFrame(F, index=m.index).replace([np.inf, -np.inf], np.nan)
    return X, G


def build_labels(close: pd.Series, horizons: list[int], k: float, mode: str = "three_class",
                 open_: pd.Series | None = None, band_points: float | None = None,
                 band_pct: float | None = None) -> dict[int, pd.DataFrame]:
    """Forward labels. Row t's label uses close[t+h] -> only usable once t+h has passed.

    class: 0 = down, 1 = sideways, 2 = up (sideways band scales with volatility)
    """
    sigma = ewma_vol(close)
    out = {}
    for hz in horizons:
        fwd = np.log(close.shift(-hz) / close)
        if band_points is not None:          # fixed points, known at t because close_t is known
            band = np.log1p(band_points / close)
        elif band_pct is not None:
            band = pd.Series(np.log1p(band_pct), index=close.index).where(sigma.notna())
        else:
            band = k * sigma * np.sqrt(hz)
        if band_points is not None:          # exact points: up if close[t+h] - close[t] >= X
            diff = close.shift(-hz) - close
            cls = pd.Series(np.where(diff >= band_points, 2, np.where(diff <= -band_points, 0, 1)), index=close.index)
        elif band_pct is not None:            # exact percent: up if close[t+h]/close[t]-1 >= p, down if <= -p
            chg = close.shift(-hz) / close - 1
            cls = pd.Series(np.where(chg >= band_pct, 2, np.where(chg <= -band_pct, 0, 1)), index=close.index)
        elif mode == "binary":
            cls = pd.Series(np.where(fwd > 0, 2, 0), index=close.index)
        else:
            cls = pd.Series(np.where(fwd >= band, 2, np.where(fwd <= -band, 0, 1)), index=close.index)
        cls[fwd.isna() | band.isna()] = -1
        df = pd.DataFrame({"ret": fwd, "cls": cls, "sigma": sigma, "band": band})
        if open_ is not None:   # next session's open-to-close move (what a trader acting at the open gets)
            df["ret_oc"] = np.log(close.shift(-1) / open_.shift(-1)) if hz == 1 else np.nan
        out[hz] = df
    return out


def regime_inputs(close: pd.Series) -> pd.DataFrame:
    r = np.log(close).diff()
    return pd.DataFrame({"ret5": r.rolling(5).sum(),
                         "logvol": np.log(r.rolling(20).std() + 1e-6)}, index=close.index)
