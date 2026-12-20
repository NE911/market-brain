"""World markets ON vs OFF (see WORLD_PROTOCOL.md). Usage: python -m experiments.world_ablation nifty|sensex on|off"""
import json, sys
from pathlib import Path
import numpy as np
from brain.brain import Brain
from brain.lab.backtest import make_config, predictions_frame
from brain.lab.data import prepare
from brain.lab.symbols import resolve

which, flag = sys.argv[1], sys.argv[2] == "on"
inst = resolve("nifty 50" if which == "nifty" else "sensex", "NSE" if which == "nifty" else "BSE")
d_dir, _ = prepare(inst)
cfg = make_config(inst, d_dir, 5, None, "pre_open", world=flag)
cfg = type(cfg)(**{**cfg.__dict__, "ledger_path": f"ledger_lab/ablation_{inst.key}_{'world' if flag else 'noworld'}.sqlite"})
b = Brain(cfg, verbose=False)
out = b.run(label=f"world-ablation-{which}-{flag}", mode="final")
d = predictions_frame(b, out["results"][1])
P = d[["p_down", "p_side", "p_up"]].to_numpy(); y = d["actual_class"].to_numpy()
ok = y >= 0
d["ll"] = np.nan
d.loc[ok, "ll"] = -np.log(np.clip(P[ok, y[ok].astype(int)], 1e-9, 1))
Path("experiments/out_world").mkdir(parents=True, exist_ok=True)
d.to_csv(f"experiments/out_world/{which}_{'on' if flag else 'off'}.csv", index=False)
dev = d[d["date"] <= "2022-12-31"]; chk = d[d["date"] > "2022-12-31"]
print(json.dumps({"which": which, "world": flag, "dev_acc": dev["correct"].mean(), "chk_acc": chk["correct"].mean(),
                  "dev_ll": dev["ll"].mean(), "chk_ll": chk["ll"].mean(), "n": len(d)}))
