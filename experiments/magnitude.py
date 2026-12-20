"""Magnitude study: tiny moves (2-5 points) and big moves (2-5 %).

Same discipline as the ladder: point-in-time features (tested), walk-forward, expanding window,
retrain every 21 sessions, purge + 2-day embargo, decisions fixed on 2017-2022, reported on 2023-2026.

usage: python experiments/magnitude.py
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
from brain import BrainConfig  # noqa: E402
from brain.data import load_market  # noqa: E402
from brain.features import build_features  # noqa: E402
from ladder import LADDER  # noqa: E402

DEV_END = pd.Timestamp("2022-12-31")
START_ROWS, RETRAIN, EMBARGO = 260 + 250 + 3, 63, 2   # retrain every 63 sessions (compute limits)


def walk_forward(X: np.ndarray, y: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Probability of y=1 for every row from START_ROWS on, using only rows whose label is known."""
    n = len(y); out = np.full(n, np.nan)
    for i in range(START_ROWS, n, RETRAIN):
        tr = np.arange(260, i - 1 - EMBARGO + 1)
        tr = tr[valid[tr]]
        if y[tr].sum() < 5:
            continue
        lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                           LogisticRegression(C=0.05, class_weight="balanced", max_iter=3000))
        gb = HistGradientBoostingClassifier(max_iter=30, learning_rate=0.1, max_depth=3, min_samples_leaf=40,
                                            l2_regularization=10.0, class_weight="balanced", random_state=7)
        lr.fit(X[tr], y[tr]); gb.fit(X[tr], y[tr])
        blk = np.arange(i, min(i + RETRAIN, n))
        out[blk] = 0.5 * lr.predict_proba(X[blk])[:, 1] + 0.5 * gb.predict_proba(X[blk])[:, 1]
    return out


def flag_stats(p, y, dates, top=(0.05, 0.10, 0.20)):
    res = {}
    dev = (dates <= DEV_END) & np.isfinite(p); con = (dates > DEV_END) & np.isfinite(p)
    for name, m in (("dev", dev), ("confirm", con)):
        yy, pp = y[m], p[m]
        d = {"days": int(m.sum()), "events": int(yy.sum()), "base_rate": float(yy.mean())}
        d["auc"] = float(roc_auc_score(yy, pp)) if 0 < yy.sum() < len(yy) else None
        res[name] = d
    for q in top:   # threshold fixed on dev, applied to confirm
        thr = np.nanquantile(p[dev], 1 - q)
        for name, m in (("dev", dev), ("confirm", con)):
            f = m & (p >= thr)
            res[name][f"flag_top{int(q*100)}%"] = {
                "flagged_days": int(f.sum()),
                "precision": float(y[f].mean()) if f.any() else None,          # P(event | flagged)
                "recall": float(y[f].sum() / max(y[m].sum(), 1)),              # share of events caught
                "lift_vs_base": float(y[f].mean() / max(y[m].mean(), 1e-9)) if f.any() else None}
    return res


def main():
    out = {}
    for timing in ("after_close", "pre_open"):
        cfg = replace(BrainConfig.load("config_real.json"), prediction_time=timing)
        m, _ = load_market(cfg)
        X, _ = build_features(m, LADDER["F"], timing)
        close = m["close"]
        ret = np.log(close.shift(-1) / close).to_numpy()          # next-session close-to-close
        pts = (close.shift(-1) - close).to_numpy()
        valid = np.isfinite(ret)
        dates = m.index
        block = {}
        for thr in (0.02, 0.03, 0.05):
            y = (np.abs(ret) >= thr).astype(int)
            p = walk_forward(X.to_numpy(), y, valid)
            block[f"big_move_>={int(thr*100)}%"] = flag_stats(p, y, dates)
            if thr == 0.02:
                np.save(f"/tmp/p_big2_{timing}.npy", p)
        for k in (2, 5):
            y = (np.abs(pts) <= k).astype(int)
            p = walk_forward(X.to_numpy(), y, valid)
            block[f"tiny_move_<={k}pts"] = flag_stats(p, y, dates)
        out[timing] = block
        print(timing, "done", flush=True)
    # direction on moved days, using the ladder's pre-open D/F direction forecasts
    n = pd.read_csv("data_real/nifty50.csv", parse_dates=["date"]).set_index("date")
    dir_res = {}
    for v in ("A_after_close", "D_pre_open", "F_pre_open"):
        r = pd.read_pickle(f"reports_real/ladder/{v}.pkl")
        P = np.stack(r["p"]); pu = P[:, 2] / (P[:, 2] + P[:, 0])
        prev = n["close"].reindex(r["date"]).to_numpy()
        movepts = (np.exp(r["ret"].to_numpy()) - 1) * prev
        hit = (pu >= 0.5) == (r["ret"].to_numpy() > 0)
        d = {}
        for label, msk in (("all days", np.ones(len(r), bool)),
                           (">=2 pts", np.abs(movepts) >= 2), (">=5 pts", np.abs(movepts) >= 5),
                           (">=2%", np.abs(r["ret"]) >= 0.02), (">=3%", np.abs(r["ret"]) >= 0.03),
                           (">=5%", np.abs(r["ret"]) >= 0.05)):
            msk = np.asarray(msk)
            d[label] = {"days": int(msk.sum()), "accuracy": float(hit[msk].mean()) if msk.any() else None}
        # direction on days the big-move model FLAGGED in advance (pre-open, top 10%, threshold from dev)
        if v != "A_after_close":
            pb = np.load("/tmp/p_big2_pre_open.npy")
            pbs = pd.Series(pb, index=pd.read_csv("data_real/nifty50.csv", parse_dates=["date"])["date"].values)
            pr = pbs.reindex(r["date"]).to_numpy()
            devm = (r["date"] <= DEV_END).to_numpy()
            thr = np.nanquantile(pr[devm], 0.90)
            for name, mm in (("dev", devm), ("confirm", ~devm)):
                f = mm & (pr >= thr)
                d[f"flagged high-risk (top10%) {name}"] = {"days": int(f.sum()), "accuracy": float(hit[f].mean()),
                                                         "share_actually_>=2%": float((np.abs(r['ret'].to_numpy()[f]) >= 0.02).mean())}
        dir_res[v] = d
    out["direction_by_move_size"] = dir_res
    Path("reports_real/magnitude_results.json").write_text(json.dumps(out, indent=1))
    print("saved reports_real/magnitude_results.json")


if __name__ == "__main__":
    main()
