"""Experiment: can next-session direction accuracy be improved honestly?

Protocol (decided BEFORE running):
  * Development period  : predictions dated 2017-02 .. 2022-12  -> choose the variant here only
  * Confirmation period : predictions dated 2023-01 .. end      -> scored once for the chosen variant
  * Every variant is logged in the ledger as a trial.

Direction metric: P(up) >= P(down) vs the sign of the realised return, over ALL sessions
(not only 'moved' days), compared with "always up" over the same sessions.

usage: python experiments/improve_direction.py [--confirm VARIANT]
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain import Brain, BrainConfig  # noqa: E402

DEV_END = pd.Timestamp("2022-12-31")

VARIANTS = {
    "A_baseline":        dict(prediction_time="after_close", label_mode="three_class"),
    "B_binary":          dict(prediction_time="after_close", label_mode="binary"),
    "C_preopen":         dict(prediction_time="pre_open", label_mode="three_class"),
    "D_preopen_binary":  dict(prediction_time="pre_open", label_mode="binary"),
    # round 2 (geopolitics / government / economic events), compared against C
    "E_preopen_events":  dict(prediction_time="pre_open", label_mode="three_class", extra_groups=["events"]),
    "F_preopen_geo":     dict(prediction_time="pre_open", label_mode="three_class", extra_groups=["geopolitics"]),
    "G_preopen_events_geo": dict(prediction_time="pre_open", label_mode="three_class",
                                 extra_groups=["events", "geopolitics"]),
}


def variant_cfg(base, name):
    v = dict(VARIANTS[name])
    extra = v.pop("extra_groups", [])
    return replace(base, **v, feature_groups=base.feature_groups + extra)


def direction_stats(r: pd.DataFrame, col="ret") -> dict:
    r = r[r[col].notna() & (r["y"] >= 0)]
    P = np.stack(r["p"])
    pu = P[:, 2] / (P[:, 2] + P[:, 0])
    up = (r[col].to_numpy() > 0)
    call = pu >= 0.5
    hit = call == up
    clim = np.stack(r["p_clim"]); cu = clim[:, 2] / (clim[:, 2] + clim[:, 0])
    brier, brier_c = (pu - up) ** 2, (cu - up) ** 2
    d = brier - brier_c
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    conf = np.abs(pu - 0.5) >= np.quantile(np.abs(pu - 0.5), 0.7)      # top 30% most confident
    return {"n": int(len(r)), "accuracy": float(hit.mean()), "always_up": float(up.mean()),
            "edge_vs_always_up": float(hit.mean() - up.mean()),
            "binom_p_vs_always_up": float(stats.binomtest(int(hit.sum()), len(hit), max(up.mean(), 1 - up.mean()),
                                                         alternative="greater").pvalue),
            "brier": float(brier.mean()), "brier_base_rate": float(brier_c.mean()),
            "brier_t_stat": float(t), "acc_top30pct_confident": float(hit[conf].mean()),
            "pct_calls_down": float((~call).mean()),
            "down_call_accuracy": float(hit[~call].mean()) if (~call).any() else None}


def run(cfg: BrainConfig, name: str) -> pd.DataFrame:
    b = Brain(cfg, verbose=False)
    out = b.run(label=f"improve-{name}", mode="final")
    b.finish({"experiment": "improve_direction", "variant": name})
    return out["results"][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_real.json")
    ap.add_argument("--confirm", help="variant to score on the confirmation period")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    base = replace(BrainConfig.load(a.config), horizons=[1])
    names = [a.confirm] if a.confirm else (a.only or list(VARIANTS))
    rows = {}
    for name in names:
        r = run(variant_cfg(base, name), name)
        part = r[r["date"] > DEV_END] if a.confirm else r[r["date"] <= DEV_END]
        res = direction_stats(part)
        if VARIANTS[name]["prediction_time"] == "pre_open":
            res["open_to_close_accuracy"] = direction_stats(part, "ret_oc")["accuracy"] if "ret_oc" in part else None
        rows[name] = res
        r.to_pickle(f"/tmp/exp_{name}.pkl")
        print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}), flush=True)
    df = pd.DataFrame(rows).T
    print("\n" + ("CONFIRMATION 2023+" if a.confirm else "DEVELOPMENT 2017-2022"))
    print(df.round(4).to_string())


if __name__ == "__main__":
    main()
