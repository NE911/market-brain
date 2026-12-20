"""10-year paper-trade test of the tool's calls (research only: no orders are ever placed).

It replays the walk-forward, out-of-sample daily calls saved by `lab backtest` and asks: if someone had
paper-traded each call, what would have happened after all Indian charges?

How a trade is simulated (fixed in advance, nothing tuned on the result)
- pre_open forecast (made at 08:45): the earliest real entry is the 09:15 open, so the trade is
  OPEN -> CLOSE of that session (intraday). The overnight gap the forecast also predicts cannot be traded.
- after_close forecast (made just before 15:30 with that day's data): enter at the CLOSE, exit at the
  next session's CLOSE (held overnight, futures).
- Size: 1 futures lot at today's lot size for indices (Nifty 65, Sensex 20, Bank Nifty 30), or Rs 2 lakh of
  shares intraday for stocks. Charges: today's (Dec 2026) brokerage, exchange, SEBI, GST, stamp duty and
  STT on every trade, also on early years (so old years look slightly worse than they really were).

Rules compared (all decided before seeing results)
- every_call:    trade every Bullish or Bearish call; skip "no clear call" days.
- confident:     only when the bigger chance is at least 55%.
- strong:        only the star (strong) calls; cut-off fitted on 2017-22 (so judge it on 2023+).
- learnt_filter: every call, but skip conditions (market regimes) where the tool's own past record,
                 counted only from earlier days, is below 52% right (self-learning, no look-ahead).
- self_pick:     self-learning: at the start of each month pick whichever rule above made the most net
                 money over the previous 500 sessions (past only); stand aside if none made money.
- always_long:   simple yardstick: buy every day.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

LOT = {"NIFTY50": 65, "BSESENSEX": 20, "NIFTYBANK": 30, "FINNIFTY": 60}
STOCK_NOTIONAL = 200_000.0
DEV_END = pd.Timestamp("2022-12-31")
RULES = ["every_call", "confident", "strong", "learnt_filter", "self_pick", "always_long"]
RULE_NAMES = {"every_call": "Every call", "confident": "Confident calls (55%+)", "strong": "Strong calls only",
              "learnt_filter": "Self-learning filter", "self_pick": "Self-learning pick", "always_long": "Always buy (yardstick)"}

# Approximate Indian charges, Dec 2026 (discount broker); the app's Learn page uses the same numbers.
RATES = {"fut": dict(stt=0.0005, exch=0.0000173, stamp=0.00002),
         "eq": dict(stt=0.00025, exch=0.0000297, stamp=0.00003)}
SEBI, GST, BROK = 0.000001, 0.18, 20.0


def charges(kind: str, qty: float, buy: float, sell: float) -> float:
    r = RATES[kind]

    def leg(v, side):
        b = min(BROK, v * 0.0003) if kind == "eq" else BROK
        ex, se = v * r["exch"], v * SEBI
        return b + ex + se + (b + ex + se) * GST + (v * r["stamp"] if side == "buy" else v * r["stt"])
    return leg(qty * buy, "buy") + leg(qty * sell, "sell")


def _prices(key: str) -> pd.DataFrame:
    p = Path("data_lab") / key / "instrument.csv"
    df = pd.read_csv(p, parse_dates=["date"]).set_index("date").sort_index()
    return df[["open", "close"]].astype(float)


def trades_frame(pred: pd.DataFrame, key: str, timing: str, strong_cut: float | None) -> pd.DataFrame:
    """One row per forecast with the paper-trade result for a 1-unit long and short."""
    px = _prices(key)
    d = pred.copy()
    d["date"] = pd.to_datetime(d["date"])
    idx = px.index
    pos = idx.searchsorted(d["date"].values)
    ok = (pos + 1 < len(idx)) & (idx[np.minimum(pos, len(idx) - 1)] == d["date"].values)
    d = d[ok].copy()
    pos = pos[ok]
    d["session"] = idx[pos + 1]                                  # the session being forecast
    if timing == "pre_open":
        d["entry"], d["exit"] = px["open"].values[pos + 1], px["close"].values[pos + 1]
    else:
        d["entry"], d["exit"] = px["close"].values[pos], px["close"].values[pos + 1]
    d = d[np.isfinite(d["entry"]) & np.isfinite(d["exit"]) & (d["entry"] > 0)]
    d["conf"] = np.maximum(d["p_up"], d["p_down"])
    d["side"] = np.where(d["p_up"] >= d["p_down"], 1, -1)
    d["is_call"] = d["signal"].isin(["BULLISH", "BEARISH"])
    d["is_strong"] = (d["conf"] >= strong_cut) if strong_cut else False
    is_index = key in LOT
    d["qty"] = LOT[key] if is_index else np.floor(STOCK_NOTIONAL / d["entry"])
    kind = "fut" if is_index else "eq"
    d["cost"] = [charges(kind, q, e, x) for q, e, x in zip(d["qty"], d["entry"], d["exit"])]
    d["move"] = d["exit"] - d["entry"]
    d["hit"] = np.sign(d["move"]) == d["side"]
    return d.reset_index(drop=True)


def _regime_trust(d: pd.DataFrame, look=500, min_n=60, floor=0.52) -> np.ndarray:
    """Self-learning filter: trust a regime only if the tool's past record there (earlier days only) is >= floor."""
    keep = np.ones(len(d), bool)
    res = (d["actual_up"].astype(bool) == d["call_up"].astype(bool)).to_numpy()   # close-to-close record, known after the day
    reg = d["regime"].fillna("?").to_numpy()
    for i in range(len(d)):
        lo = max(0, i - look)
        past = slice(lo, max(lo, i - 1))                         # results of earlier forecasts only (one-day lag)
        m = reg[past] == reg[i]
        if m.sum() >= min_n and res[past][m].mean() < floor:
            keep[i] = False
    return keep


def run_rules(d: pd.DataFrame) -> dict[str, np.ndarray]:
    """Return per-rule position (+1 long, -1 short, 0 flat) for every row."""
    pos = {}
    pos["every_call"] = np.where(d["is_call"], d["side"], 0)
    pos["confident"] = np.where(d["is_call"] & (d["conf"] >= 0.55), d["side"], 0)
    pos["strong"] = np.where(d["is_strong"], d["side"], 0)
    pos["learnt_filter"] = np.where(d["is_call"] & _regime_trust(d), d["side"], 0)
    pos["always_long"] = np.ones(len(d), int)
    # self_pick: monthly choice by trailing 500-session net result, past only
    net = {r: _net(d, pos[r]) for r in ("every_call", "confident", "strong", "learnt_filter")}
    months = d["session"].dt.to_period("M").to_numpy()
    choice, chosen = np.zeros(len(d), int), []
    cur, cur_m = None, None
    for i in range(len(d)):
        if months[i] != cur_m:
            cur_m = months[i]
            lo = max(0, i - 500)
            if i - lo >= 120:
                score = {r: float(net[r][lo:i - 1].sum()) if i > 1 else 0.0 for r in net}
                best = max(score, key=score.get)
                cur = best if score[best] > 0 else None
            else:
                cur = None
            chosen.append((str(cur_m), cur))
        choice[i] = pos[cur][i] if cur else 0
    pos["self_pick"] = choice
    pos["_self_pick_log"] = chosen
    return pos


def _net(d: pd.DataFrame, p: np.ndarray) -> np.ndarray:
    p = np.asarray(p)
    return np.where(p != 0, p * d["move"].to_numpy() * d["qty"].to_numpy() - d["cost"].to_numpy(), 0.0)


def _stats(d: pd.DataFrame, p: np.ndarray, mask=None) -> dict:
    p = np.asarray(p)
    m = np.ones(len(d), bool) if mask is None else np.asarray(mask)
    t = m & (p != 0)
    n = int(t.sum())
    if n == 0:
        return {"trades": 0}
    pts = (p * d["move"].to_numpy())[t]
    gross = (pts * d["qty"].to_numpy()[t])
    cost = d["cost"].to_numpy()[t]
    net = gross - cost
    eq = np.cumsum(net)
    dd = float((np.maximum.accumulate(np.concatenate([[0], eq])) - np.concatenate([[0], eq])).max())
    wins, losses = net[net > 0].sum(), -net[net < 0].sum()
    return {"trades": n, "right_direction": float((np.sign(pts) > 0).mean()), "win_after_costs": float((net > 0).mean()),
            "avg_points": float(pts.mean()), "gross": float(gross.sum()), "charges": float(cost.sum()),
            "net": float(net.sum()), "net_per_trade": float(net.mean()), "max_drawdown": dd,
            "profit_factor": float(wins / losses) if losses > 0 else None,
            "trades_per_year": float(n / max((d["session"][m].max() - d["session"][m].min()).days / 365.25, 1e-9))}


def evaluate(pred: pd.DataFrame, key: str, timing: str, strong_cut: float | None) -> dict:
    d = trades_frame(pred, key, timing, strong_cut)
    pos = run_rules(d)
    dev, chk = (d["session"] <= DEV_END).to_numpy(), (d["session"] > DEV_END).to_numpy()
    out = {"timing": timing, "period": f"{d['session'].min():%d %b %Y} to {d['session'].max():%d %b %Y}",
           "size": f"1 lot of {LOT[key]} (futures)" if key in LOT else f"Rs {STOCK_NOTIONAL:,.0f} of shares, intraday",
           "trade": "09:15 open to close, same day" if timing == "pre_open" else "close to next close, held overnight",
           "strong_cutoff": strong_cut, "rules": {}}
    years = sorted(d["session"].dt.year.unique())
    for r in RULES:
        p = pos[r]
        net = _net(d, p)
        wk = pd.Series(np.cumsum(net), index=d["session"]).resample("W").last().dropna()
        out["rules"][r] = {"name": RULE_NAMES[r], "all": _stats(d, p), "dev_2017_2022": _stats(d, p, dev),
                           "check_2023_on": _stats(d, p, chk),
                           "by_year": {int(y): _stats(d, p, (d["session"].dt.year == y).to_numpy()) for y in years},
                           "curve": [[f"{i:%Y-%m-%d}", round(float(v), 0)] for i, v in wk.items()]}
    out["self_pick_log"] = pos["_self_pick_log"][-24:]
    out["verdict"] = verdict(out)
    return out


def verdict(o: dict) -> dict:
    """Plain-words reading. 'yes' needs a rule that made money after costs on BOTH 2017-22 and 2023+ and beat
    the yardstick on 2023+; one good period alone is easily luck when several rules are tried."""
    rules = [r for r in RULES if r != "always_long"]
    chk = {r: o["rules"][r]["check_2023_on"] for r in RULES}
    dev = {r: o["rules"][r]["dev_2017_2022"] for r in RULES}
    if not any(o["rules"][r]["all"].get("trades") for r in rules):
        return {"level": "none", "best_rule": None,
                "text": "At this move size the tool made no Up/Down calls, so there was nothing to trade."}
    yard = chk["always_long"].get("net", 0.0)
    both = [r for r in rules if chk[r].get("trades", 0) >= 20 and chk[r].get("net", 0) > 0 and dev[r].get("net", 0) > 0
            and chk[r]["net"] > yard]
    if both:
        best = max(both, key=lambda r: chk[r]["net"])
        return {"level": "yes", "best_rule": best,
                "text": f"'{RULE_NAMES[best]}' made money after charges in both 2017-22 and 2023+, and beat simply buying every day. "
                        "Still a paper result: several rules were compared, so expect less in real life."}
    some = [r for r in rules if chk[r].get("trades", 0) >= 20 and chk[r].get("net", 0) > 0]
    if some:
        best = max(some, key=lambda r: chk[r]["net"])
        return {"level": "partly", "best_rule": best,
                "text": f"'{RULE_NAMES[best]}' made money after charges on 2023+, but not in 2017-22 as well, so it may be luck."}
    best = max((r for r in rules if chk[r].get("trades", 0)), key=lambda r: chk[r].get("net", -1e18), default=None)
    return {"level": "no", "best_rule": best,
            "text": "After charges, none of the tool's rules made money on the 2023+ check. The calls may still be useful "
                    "as information, but not as a trading signal on their own with this way of trading."}


def run(stem: str, key: str, timing: str, out_dir="reports_lab") -> dict:
    out_dir = Path(out_dir)
    pred = pd.read_csv(out_dir / f"{stem}_predictions.csv")
    summ = json.loads((out_dir / f"{stem}_summary.json").read_text())
    cal = summ.get("calibration") or {}
    cut = next((t.get("cutoff") for t in cal.get("strong", []) if t.get("tier") == "strong"), None)
    res = evaluate(pred, key, timing, cut)
    core = stem[len("lab_"):-len("_" + timing)]
    res.update({"stem": stem, "key": key, "name": (summ.get("next_session_forecast") or {}).get("name") or key,
                "threshold": core.rsplit("_", 1)[1].replace("points", " points").replace("pct", "%")})
    (out_dir / f"strategy_{stem}.json").write_text(json.dumps(res, default=_js))
    return res


def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if math.isnan(o) else float(o)
    return str(o)


def run_all(out_dir="reports_lab") -> list[dict]:
    """Run for every saved 10-year test (one per instrument/threshold/timing)."""
    out = []
    for p in sorted(Path(out_dir).glob("lab_*_predictions.csv")):
        stem = p.name[:-len("_predictions.csv")]
        timing = "after_close" if stem.endswith("after_close") else "pre_open"
        core = stem[len("lab_"):-len("_" + timing)]
        key = core.rsplit("_", 1)[0]
        if not (Path("data_lab") / key / "instrument.csv").exists():
            continue
        out.append(run(stem, key, timing, out_dir))
    return out


def index(out_dir="reports_lab") -> list[dict]:
    """Small list for the app: one line per saved strategy test."""
    rows = []
    for p in sorted(Path(out_dir).glob("strategy_*.json")):
        s = json.loads(p.read_text())
        rows.append({"stem": s["stem"], "key": s["key"], "name": s.get("name"), "threshold": s.get("threshold"),
                     "timing": s["timing"], "period": s["period"],
                     "verdict": s["verdict"], "trade": s["trade"], "size": s["size"]})
    return rows
