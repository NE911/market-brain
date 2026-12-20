"""Asian opening gaps ON vs OFF (see ASIA_PROTOCOL.md). Usage: python -m experiments.asia_ablation nifty|sensex on|off"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from brain.brain import Brain
from brain.config import SeriesSpec
from brain.lab.backtest import make_config, predictions_frame
from brain.lab.data import prepare
from brain.lab.symbols import resolve

ASIA = ["nikkei.csv", "kospi.csv", "hangseng.csv", "shanghai.csv"]


def build_gap_files(d_dir: Path, placebo: bool = False) -> None:
    """asia_gap.csv / asia_gap_hsi.csv dated by Indian session t, value = gap on the NEXT Indian session's date."""
    ind = pd.read_csv(d_dir / "instrument.csv", parse_dates=["date"])["date"].sort_values().reset_index(drop=True)
    nxt = ind.shift(-1)
    gaps = {}
    for f in ASIA:
        a = pd.read_csv(d_dir / f, parse_dates=["date"]).set_index("date").sort_index()
        g = (a["open"] / a["close"].shift(1) - 1).where(lambda x: x.abs() < 0.15)
        gaps[f] = g
    G = pd.DataFrame(gaps)
    rows = []
    if placebo:                                           # stale info: the gap of row t's OWN date (known a day earlier)
        nxt = ind
    for t, s in zip(ind, nxt):
        if pd.isna(s):
            v = h = 0.0                                   # live row: filled by the morning run, 0 in tests
        else:
            day = G.loc[G.index == s]
            v = float(day.mean(axis=1).iloc[0]) if len(day) and day.notna().any(axis=1).iloc[0] else 0.0
            h = float(day["hangseng.csv"].iloc[0]) if len(day) and pd.notna(day["hangseng.csv"].iloc[0]) else 0.0
        rows.append((t, v, h))
    out = pd.DataFrame(rows, columns=["date", "close", "hsi"])
    out[["date", "close"]].to_csv(d_dir / "asia_gap.csv", index=False)
    out[["date", "hsi"]].rename(columns={"hsi": "close"}).to_csv(d_dir / "asia_gap_hsi.csv", index=False)


if __name__ == "__main__":
    which, flag = sys.argv[1], sys.argv[2] in ("on", "placebo")
    placebo = sys.argv[2] == "placebo"
    inst = resolve("nifty 50" if which == "nifty" else "sensex", "NSE" if which == "nifty" else "BSE")
    d_dir, _ = prepare(inst)
    build_gap_files(Path(d_dir), placebo)
    cfg = make_config(inst, d_dir, 5, None, "pre_open")
    extra = list(cfg.extra_series) + [SeriesSpec("asiagap", "asia_gap.csv", 0), SeriesSpec("asiagaphsi", "asia_gap_hsi.csv", 0)]
    groups = list(cfg.feature_groups) + (["asia"] if flag else [])
    cfg = type(cfg)(**{**cfg.__dict__, "extra_series": extra, "feature_groups": groups,
                       "ledger_path": f"ledger_lab/ablation_{inst.key}_{sys.argv[2]}.sqlite"})
    b = Brain(cfg, verbose=False)
    out = b.run(label=f"asia-ablation-{which}-{flag}", mode="final")
    d = predictions_frame(b, out["results"][1])
    P = d[["p_down", "p_side", "p_up"]].to_numpy(); y = d["actual_class"].to_numpy()
    ok = y >= 0
    d["ll"] = np.nan
    d.loc[ok, "ll"] = -np.log(np.clip(P[ok, y[ok].astype(int)], 1e-9, 1))
    Path("experiments/out_asia").mkdir(parents=True, exist_ok=True)
    d.to_csv(f"experiments/out_asia/{which}_{sys.argv[2]}.csv", index=False)
    dev = d[d["date"] <= "2022-12-31"]; chk = d[d["date"] > "2022-12-31"]
    print(json.dumps({"which": which, "asia": sys.argv[2], "dev_acc": dev["correct"].mean(), "chk_acc": chk["correct"].mean(),
                      "dev_ll": dev["ll"].mean(), "chk_ll": chk["ll"].mean(), "n": len(d)}))
