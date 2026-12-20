"""Incremental-value ladder A-F + placebo, following experiments/LADDER_PROTOCOL.md.

usage: python experiments/ladder.py [--config config_real.json]
Writes reports_real/ladder_results.json and per-run pickles in reports_real/ladder/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain import Brain, BrainConfig  # noqa: E402
from brain.agents import LedgerAgent  # noqa: E402

DEV_END = pd.Timestamp("2022-12-31")
LADDER = {
    "A": ["price"],
    "B": ["price", "technical", "volatility", "calendar"],
    "C": ["price", "derivatives", "flows"],
    "D": ["price", "global"],
    "E": ["price", "psychology", "events", "geopolitics"],
    "F": ["price", "technical", "volatility", "calendar", "derivatives", "flows", "global", "psychology",
          "events", "geopolitics"],
}
TIMING_FREE = {"A", "B", "C"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def register(cfg) -> str:
    proto = ROOT / "experiments" / "LADDER_PROTOCOL.md"
    data_hashes = {p.name: sha(p)[:16] for p in sorted(Path(cfg.data_dir).glob("*.csv"))}
    led = LedgerAgent(cfg.ledger_path)
    record = {"protocol_sha256": sha(proto), "data_sha256": data_hashes, "registered_at": time.time()}
    rid = led.start_run("ladder-protocol-registration", record, [], False)
    led.finish_run(rid, record)
    return record["protocol_sha256"]


def run_variant(cfg, vid, timing, placebo=False):
    c = replace(cfg, feature_groups=LADDER[vid], prediction_time=timing, horizons=[1])
    b = Brain(c, verbose=False)
    if placebo:
        lab = b.labels[1]
        rng = np.random.default_rng(12345)
        valid = lab["cls"] >= 0
        shuffled = lab.loc[valid, "cls"].to_numpy().copy()
        rng.shuffle(shuffled)
        lab.loc[valid, "cls"] = shuffled          # training + learning see noise; scoring uses true returns
    name = f"{'P' if placebo else vid}_{timing}"
    out = b.run(label=f"ladder-{name}", mode="final")
    b.finish({"ladder": name, "groups": LADDER[vid], "placebo": placebo})
    r = out["results"][1]
    r = r[r["ret"].notna()].copy()
    Path("reports_real/ladder").mkdir(parents=True, exist_ok=True)
    r.to_pickle(f"reports_real/ladder/{name}.pkl")
    return r


def pu_of(r):
    P = np.stack(r["p"]); return P[:, 2] / (P[:, 2] + P[:, 0])


def strat(r, ret_col, cost_bps):
    pos = np.where(r["signal"] == "BULLISH", 1.0, np.where(r["signal"] == "BEARISH", -1.0, 0.0))
    ret = r[ret_col].fillna(0).to_numpy()
    pnl = pos * ret - np.abs(np.diff(np.r_[0.0, pos])) * cost_bps / 1e4
    eq = np.cumsum(pnl); yrs = len(pnl) / 247
    return {"cagr": float(np.exp(eq[-1] / yrs) - 1), "sharpe": float(pnl.mean() / (pnl.std() + 1e-12) * np.sqrt(247)),
            "max_dd": float(np.exp((eq - np.maximum.accumulate(eq)).min()) - 1), "exposure": float(np.abs(pos).mean())}


def metrics(r, ref, ret_col):
    up = (r["ret"] > 0).to_numpy()
    pu = pu_of(r); C = np.stack(r["p_clim"]); cu = C[:, 2] / (C[:, 2] + C[:, 0])
    hit = (pu >= 0.5) == up
    b, bc = (pu - up) ** 2, (cu - up) ** 2
    out = {"n": int(len(r)), "accuracy": float(hit.mean()), "always_up": float(up.mean()),
           "brier": float(b.mean()), "brier_base": float(bc.mean()),
           "brier_vs_base_t": float((b - bc).mean() / ((b - bc).std(ddof=1) / np.sqrt(len(b))))}
    if ref is not None:
        rr = ref.set_index("date").reindex(r["date"])
        pu_a = pu_of(rr)
        ba = (pu_a - up) ** 2
        d = b - ba
        t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)) + 1e-15)
        out["brier_vs_A_t"] = float(t)
        out["brier_vs_A_p"] = float(2 * stats.t.sf(abs(t), len(d) - 1)) if np.isfinite(t) and d.std() > 0 else 1.0
        ha = (pu_a >= 0.5) == up
        x, y = int((hit & ~ha).sum()), int((~hit & ha).sum())
        out["mcnemar_vs_A"] = f"+{x}/-{y}"
    if ret_col == "ret_oc":
        oc = r["ret_oc"].to_numpy(); m = np.isfinite(oc)
        out["open_to_close_accuracy"] = float(((pu[m] >= 0.5) == (oc[m] > 0)).mean())
    for cost in (5, 10):
        out[f"strategy_{cost}bps"] = strat(r, ret_col, cost)
    hold = r[ret_col].fillna(0).to_numpy(); eq = np.cumsum(hold)
    out["hold_cagr"] = float(np.exp(eq[-1] / (len(hold) / 247)) - 1)
    out["hold_sharpe"] = float(hold.mean() / hold.std() * np.sqrt(247))
    return out


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1]); m = len(items); adj = {}; running = 0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p)); adj[k] = running
    return adj


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config_real.json")
    a = ap.parse_args()
    cfg = BrainConfig.load(a.config)
    proto_hash = register(cfg)
    print("protocol registered:", proto_hash[:16], flush=True)
    runs = {}
    for vid in LADDER:
        for timing in (["after_close"] if vid in TIMING_FREE else ["after_close", "pre_open"]):
            t0 = time.time()
            runs[(vid, timing)] = run_variant(cfg, vid, timing)
            print(f"ran {vid} {timing} in {time.time() - t0:.0f}s", flush=True)
    for vid in TIMING_FREE:
        runs[(vid, "pre_open")] = runs[(vid, "after_close")]
    t0 = time.time(); runs[("P", "pre_open")] = run_variant(cfg, "F", "pre_open", placebo=True)
    print(f"ran placebo in {time.time() - t0:.0f}s", flush=True)

    results = {"protocol_sha256": proto_hash}
    for timing, ret_col in (("after_close", "ret"), ("pre_open", "ret_oc")):
        for period, sel in (("dev", lambda d: d <= DEV_END), ("confirm", lambda d: d > DEV_END), ("full", lambda d: d == d)):
            ref = runs[("A", timing)]; ref = ref[sel(ref["date"])]
            block = {}
            for vid in list(LADDER) + (["P"] if timing == "pre_open" else []):
                r = runs[(vid, timing)]; r = r[sel(r["date"])]
                block[vid] = metrics(r, None if vid == "A" else ref, ret_col)
            adj = holm({v: block[v]["brier_vs_A_p"] for v in "BCDEF"})
            for v, p in adj.items():
                block[v]["brier_vs_A_p_holm"] = p
            results[f"{timing}|{period}"] = block
    # stability: accuracy by year and regime (full period)
    stab = {}
    for key in [("A", "after_close"), ("F", "after_close"), ("D", "pre_open"), ("F", "pre_open"), ("P", "pre_open")]:
        r = runs[key].copy(); r["hit"] = (pu_of(r) >= 0.5) == (r["ret"] > 0)
        stab[f"{key[0]}_{key[1]}"] = {
            "by_year": r.groupby(r["date"].dt.year)["hit"].mean().round(4).to_dict(),
            "by_regime": r.groupby(r["regime_label"].str.replace(" (transition)", "", regex=False))["hit"].agg(["mean", "size"]).round(4).to_dict()}
    stab["always_up_by_year"] = runs[("A", "after_close")].assign(u=lambda x: x["ret"] > 0).groupby(
        runs[("A", "after_close")]["date"].dt.year)["u"].mean().round(4).to_dict()
    results["stability"] = stab
    Path("reports_real/ladder_results.json").write_text(json.dumps(results, indent=1, default=str))
    print("saved reports_real/ladder_results.json")


if __name__ == "__main__":
    main()
