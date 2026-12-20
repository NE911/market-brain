"""Robustness round for ladder variant D (pre-open, price+global). See ROBUSTNESS_PROTOCOL.md."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
from brain import Brain, BrainConfig  # noqa: E402
from brain.agents import LedgerAgent  # noqa: E402
from ladder import LADDER  # noqa: E402

DEV_END = pd.Timestamp("2022-12-31")
BASE = dict(feature_groups=LADDER["D"], prediction_time="pre_open", horizons=[1])
RUNS = {
    "R1_seed11": dict(seed=11), "R2_seed23": dict(seed=23),
    "R3_retrain10": dict(retrain_every=10), "R4_retrain42": dict(retrain_every=42),
    "R5_rolling750": dict(window="rolling", rolling_rows=750),
    "R6_logistic_only": dict(experts=["logistic"]), "R7_gbm_only": dict(experts=["gbm"]),
}
PLACEBO_SEEDS = {"P1": 101, "P2": 202, "P3": 303}


def acc(r, col="ret"):
    r = r[r[col].notna()]
    P = np.stack(r["p"]); pu = P[:, 2] / (P[:, 2] + P[:, 0])
    return (pu >= 0.5) == (r[col].to_numpy() > 0), (r[col].to_numpy() > 0)


def summarise(r):
    out = {}
    for name, sel in (("full", r["date"] == r["date"]), ("dev", r["date"] <= DEV_END), ("confirm", r["date"] > DEV_END)):
        h, up = acc(r[sel])
        out[name] = {"n": int(len(h)), "accuracy": float(h.mean()), "always_up": float(up.mean())}
    h, _ = acc(r, "ret_oc")
    out["open_to_close_accuracy"] = float(h.mean())
    return out


def block_bootstrap(hit, up, block=20, reps=2000, seed=1):
    rng = np.random.default_rng(seed); n = len(hit); nb = int(np.ceil(n / block))
    accs, edges = [], []
    for _ in range(reps):
        starts = rng.integers(0, n - block, nb)
        idx = (starts[:, None] + np.arange(block)[None]).ravel()[:n]
        a = hit[idx].mean(); accs.append(a); edges.append(a - up[idx].mean())
    q = lambda x: [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]
    return {"accuracy_95ci": q(accs), "edge_vs_always_up_95ci": q(edges)}


def run(cfg, label, placebo_seed=None):
    b = Brain(cfg, verbose=False)
    if placebo_seed is not None:
        lab = b.labels[1]; valid = lab["cls"] >= 0
        s = lab.loc[valid, "cls"].to_numpy().copy(); np.random.default_rng(placebo_seed).shuffle(s)
        lab.loc[valid, "cls"] = s
    out = b.run(label=f"robust-{label}", mode="final")
    b.finish({"robustness": label})
    r = out["results"][1]
    return r[r["ret"].notna()].copy()


def main():
    base_cfg = replace(BrainConfig.load("config_real.json"), **BASE)
    proto = ROOT / "experiments" / "ROBUSTNESS_PROTOCOL.md"
    led = LedgerAgent(base_cfg.ledger_path)
    rec = {"protocol_sha256": hashlib.sha256(proto.read_bytes()).hexdigest()}
    rid = led.start_run("robustness-protocol-registration", rec, [], False); led.finish_run(rid, rec)
    print("protocol", rec["protocol_sha256"][:16], flush=True)

    res = {"protocol_sha256": rec["protocol_sha256"]}
    base = pd.read_pickle("reports_real/ladder/D_pre_open.pkl")     # identical config to the ladder's D
    res["BASE_D"] = summarise(base)
    h, up = acc(base); res["BASE_D"]["bootstrap"] = block_bootstrap(h, up)
    for name, ch in RUNS.items():
        t0 = time.time(); r = run(replace(base_cfg, **ch), name); res[name] = summarise(r)
        print(f"{name}: full {res[name]['full']['accuracy']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    for name, sd in PLACEBO_SEEDS.items():
        t0 = time.time(); r = run(base_cfg, name, sd); res[name] = summarise(r)
        print(f"{name}: full {res[name]['full']['accuracy']:.4f}  ({time.time() - t0:.0f}s)", flush=True)

    R = [res[k]["full"]["accuracy"] for k in RUNS] + [res["BASE_D"]["full"]["accuracy"]]
    up_full = res["BASE_D"]["full"]["always_up"]
    res["verdict"] = {
        "all_R_beat_always_up_full_and_confirm": all(
            res[k][p]["accuracy"] > res[k][p]["always_up"] for k in list(RUNS) + ["BASE_D"] for p in ("full", "confirm")),
        "R_spread_pts": float(100 * (max(R) - min(R))),
        "R_spread_ok(<=3pts)": bool(100 * (max(R) - min(R)) <= 3),
        "bootstrap_edge_excludes_0": bool(res["BASE_D"]["bootstrap"]["edge_vs_always_up_95ci"][0] > 0),
        "placebos_ok": all(res[p]["full"]["accuracy"] <= up_full + 0.02 for p in PLACEBO_SEEDS)}
    Path("reports_real/robustness_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["verdict"], indent=1))


if __name__ == "__main__":
    main()
