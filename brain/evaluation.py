"""Evaluation: probabilistic scores, calibration, significance and overfitting checks."""
from __future__ import annotations

import numpy as np
import pandas as pd
try:
    from scipy import stats
except Exception:  # minimal fallback (phones without scipy)
    import math

    class _Norm:
        @staticmethod
        def cdf(x):
            return 0.5 * (1 + math.erf(float(x) / math.sqrt(2)))

        @staticmethod
        def sf(x):
            return 1 - _Norm.cdf(x)

        @staticmethod
        def ppf(p):
            lo, hi = -10.0, 10.0
            for _ in range(80):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if _Norm.cdf(mid) < p else (lo, mid)
            return (lo + hi) / 2

    class stats:  # noqa: N801
        norm = _Norm

        @staticmethod
        def skew(x):
            x = np.asarray(x, float); d = x - x.mean(); return float((d ** 3).mean() / (d.std() ** 3 + 1e-18))

        @staticmethod
        def kurtosis(x, fisher=True):
            x = np.asarray(x, float); d = x - x.mean(); k = float((d ** 4).mean() / (d.var() ** 2 + 1e-18))
            return k - 3 if fisher else k


def logloss(P, y):
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-6, 1))


def brier(P, y):
    Y = np.eye(3)[y]
    return ((P - Y) ** 2).sum(1)


def ece(P, y, bins=10):
    conf = P.max(1); pred = P.argmax(1); hit = (pred == y).astype(float)
    edges = np.linspace(1 / 3, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf < hi)
        if m.any():
            e += m.mean() * abs(hit[m].mean() - conf[m].mean())
    return float(e)


def directional_accuracy(P, y):
    """Accuracy of up-vs-down call on days that actually moved (ignores sideways outcomes)."""
    m = y != 1
    call = np.where(P[:, 2] >= P[:, 0], 2, 0)
    return float((call[m] == y[m]).mean()) if m.any() else np.nan


def diebold_mariano(loss_a, loss_b, h=1):
    """H0: equal predictive accuracy. Negative stat => A better. Newey-West variance."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d)
    if n < 30:
        return np.nan, np.nan
    dm = d - d.mean()
    lags = max(h - 1, int(n ** (1 / 3)))
    var = dm @ dm / n
    for L in range(1, lags + 1):
        var += 2 * (1 - L / (lags + 1)) * (dm[L:] @ dm[:-L]) / n
    stat = d.mean() / np.sqrt(max(var, 1e-12) / n)
    return float(stat), float(2 * stats.norm.sf(abs(stat)))


def coverage_curve(P, y, steps=(1.0, 0.8, 0.6, 0.4, 0.2, 0.1)):
    """Directional accuracy when only the most confident X% of days are kept."""
    edge = np.abs(P[:, 2] - P[:, 0])
    out = []
    for frac in steps:
        thr = np.quantile(edge, 1 - frac)
        m = edge >= thr
        out.append((frac, directional_accuracy(P[m], y[m]), int(m.sum())))
    return out


def sharpe(r, periods=252):
    r = np.asarray(r)
    return float(r.mean() / (r.std() + 1e-12) * np.sqrt(periods))


def max_drawdown(r):
    eq = np.cumsum(r)
    return float((eq - np.maximum.accumulate(eq)).min())


def deflated_sharpe(r, n_trials: int, sr_var_trials: float | None = None):
    """Bailey & Lopez de Prado (2014). Probability the true Sharpe > the best expected by luck."""
    r = np.asarray(r)
    n = len(r)
    if n < 60:
        return np.nan
    sr = r.mean() / (r.std() + 1e-12)
    sk, ku = stats.skew(r), stats.kurtosis(r, fisher=False)
    N = max(n_trials, 1)
    v = sr_var_trials if sr_var_trials is not None else 1 / n
    emc = 0.5772156649
    sr0 = np.sqrt(v) * ((1 - emc) * stats.norm.ppf(1 - 1 / N) + emc * stats.norm.ppf(1 - 1 / (N * np.e))) if N > 1 else 0.0
    z = (sr - sr0) * np.sqrt(n - 1) / np.sqrt(1 - sk * sr + (ku - 1) / 4 * sr ** 2)
    return float(stats.norm.cdf(z))


def strategy_returns(P, ret1, signal, cost_bps):
    """Long/short/flat on the 1-day signal with costs on position changes."""
    pos = np.where(signal == "BULLISH", 1.0, np.where(signal == "BEARISH", -1.0, 0.0))
    turn = np.abs(np.diff(np.r_[0.0, pos]))
    pnl = pos * ret1 - turn * cost_bps / 1e4
    return pnl, pos, turn


def evaluate(res: pd.DataFrame, experts: list[str], cost_bps: float, n_trials: int) -> dict:
    """res = Brain results for ONE horizon with realised outcomes."""
    r = res[res["y"] >= 0].copy()
    y = r["y"].to_numpy().astype(int)
    h = int(r["horizon"].iloc[0])
    models = {"ENSEMBLE": np.stack(r["p"].to_numpy())}
    for e in experts:
        models[e] = np.stack(r[f"p_{e}"].to_numpy())
    models["climatology"] = np.stack(r["p_clim"].to_numpy())
    models["persistence"] = np.stack(r["p_persist"].to_numpy())
    models["random"] = np.full((len(r), 3), 1 / 3)
    table = []
    for name, P in models.items():
        ll = logloss(P, y)
        table.append({"model": name, "log_loss": ll.mean(), "brier": brier(P, y).mean(),
                      "dir_acc": directional_accuracy(P, y), "acc_3class": float((P.argmax(1) == y).mean()),
                      "ece": ece(P, y)})
    table = pd.DataFrame(table).set_index("model")
    ens_ll = logloss(models["ENSEMBLE"], y)
    tests = {}
    for b in ["climatology", "logistic", "persistence"]:
        if b in models:
            s, p = diebold_mariano(ens_ll, logloss(models[b], y), h)
            tests[b] = {"dm_stat": s, "p_value": p}
    P = models["ENSEMBLE"]
    hit = np.where(y != 1, (np.where(P[:, 2] >= P[:, 0], 2, 0) == y).astype(float), np.nan)
    base_regime = r["regime_label"].str.replace(" (transition)", "", regex=False)
    by_regime = r.assign(ll=ens_ll, hit=hit, base=base_regime).groupby("base").agg(
        days=("ll", "size"), log_loss=("ll", "mean"), dir_acc=("hit", "mean"))
    clim_ll = logloss(models["climatology"], y)
    by_regime["clim_log_loss"] = pd.Series(clim_ll, index=r.index).groupby(base_regime).mean()
    by_regime["skill_%"] = 100 * (1 - by_regime["log_loss"] / by_regime["clim_log_loss"])
    by_year = pd.DataFrame({"ens": ens_ll, "clim": clim_ll}, index=r.index).groupby(r["date"].dt.year).mean()
    cov_in = ((r["ret"] >= r["lo"]) & (r["ret"] <= r["hi"])).mean()
    out = {"horizon": h, "n": int(len(r)), "table": table, "dm_tests": tests, "by_regime": by_regime,
           "by_year": by_year, "coverage_curve": coverage_curve(P, y), "range_coverage": float(cov_in),
           "abstain_rate": float((r["signal"] == "UNCERTAIN").mean())}
    if h == 1:
        pnl, pos, turn = strategy_returns(P, r["ret"].to_numpy(), r["signal"].to_numpy(), cost_bps)
        bh = r["ret"].to_numpy()
        out["strategy"] = {"sharpe": sharpe(pnl), "buyhold_sharpe": sharpe(bh), "max_dd": max_drawdown(pnl),
                           "buyhold_max_dd": max_drawdown(bh), "turnover_per_yr": float(turn.mean() * 252),
                           "exposure": float(np.abs(pos).mean()),
                           "deflated_sharpe_prob": deflated_sharpe(pnl, n_trials), "n_trials": n_trials,
                           "equity": np.cumsum(pnl).tolist(), "bh_equity": np.cumsum(bh).tolist()}
    return out
