"""10-year walk-forward backtest for any symbol, with an X-point or X-% threshold and reasoned examples.

The engine is the same Brain used everywhere else: point-in-time features, expanding-window
retraining every 21 sessions, purge + embargo, predictions written to a ledger before outcomes.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..brain import Brain
from ..config import BrainConfig, SeriesSpec
from ..events import upcoming_events
from . import html as H
from .data import prepare
from .explain import build_reasoning, reliability_table
from .symbols import Instrument

DEV_END = pd.Timestamp("2022-12-31")


def threshold_text(points=None, pct=None) -> str:
    return f"{points:g} points" if points is not None else f"{100 * pct:g}%"


USE_ASIA = True      # Asian opening gaps (pre-open only): adopted 20 Dec 2026, experiments/ASIA_PROTOCOL.md
USE_WORLD = False    # world markets as model inputs: below the pre-set bar (experiments/WORLD_RESULTS.md); shown as reasoning instead


def make_config(inst: Instrument, data_dir: Path, points=None, pct=None, timing="pre_open", world=None) -> BrainConfig:
    world = USE_WORLD if world is None else world
    groups = ["price", "technical", "derivatives", "global", "calendar"] + (["market"] if inst.kind == "stock" else [])
    extra = [SeriesSpec("vix", "india_vix.csv", 0), SeriesSpec("spx", "sp500.csv", 1), SeriesSpec("us10y", "us10y.csv", 1),
             SeriesSpec("crude", "crude.csv", 1), SeriesSpec("usdinr", "usdinr.csv", 0), SeriesSpec("dxy", "dxy.csv", 1)]
    from ..world import WORLD
    for name, (_t, f, lag, _r, _l) in WORLD.items():      # loaded for the world panel even when not a model input
        extra.append(SeriesSpec(name, f, lag))
    if world:
        groups.append("world")
    if USE_ASIA and timing == "pre_open":
        from .asia import build_gap_files
        if build_gap_files(data_dir).get("ok"):
            extra += [SeriesSpec("asiagap", "asia_gap.csv", 0), SeriesSpec("asiagaphsi", "asia_gap_hsi.csv", 0)]
            groups.append("asia")
    if inst.kind == "stock":
        extra.append(SeriesSpec("bench", "bench.csv", 0))
    tag = (f"{points:g}pts" if points is not None else f"{100 * pct:g}pct") + "_" + timing + ("_world" if world else "") + \
          ("_asia" if "asia" in groups else "")
    return BrainConfig(data_dir=str(data_dir), index_file="instrument.csv", extra_series=extra, horizons=[1],
                       min_train_rows=250, feature_groups=groups, prediction_time=timing,
                       band_points=points, band_pct=pct, ledger_path=f"ledger_lab/{inst.key}_{tag}.sqlite")


def predictions_frame(brain: Brain, res: pd.DataFrame) -> pd.DataFrame:
    close = brain.market["close"]
    P = np.stack(res["p"])
    d = pd.DataFrame({"date": res["date"].values, "p_down": P[:, 0], "p_side": P[:, 1], "p_up": P[:, 2],
                      "signal": res["signal"].values, "regime": res["regime_label"].values,
                      "mu": res["mu"].values, "lo": res["lo"].values, "hi": res["hi"].values})
    d["close"] = close.reindex(d["date"]).to_numpy()
    nxt = close.shift(-1).reindex(d["date"]).to_numpy()
    d["actual_points"] = nxt - d["close"]
    d["actual_pct"] = nxt / d["close"] - 1
    d["actual_class"] = res["y"].values
    d["actual_up"] = d["actual_points"] > 0
    d["call_up"] = d["p_up"] >= d["p_down"]
    d["correct"] = d["call_up"] == d["actual_up"]
    d["expected_points"] = d["close"] * (np.exp(d["mu"]) - 1)
    d["ret_oc"] = res["ret_oc"].values
    return d[d["actual_points"].notna()].reset_index(drop=True)


def summarise(d: pd.DataFrame, points=None, pct=None, placebo_acc=None) -> dict:
    thr_moved = (d["actual_points"].abs() >= points) if points is not None else (d["actual_pct"].abs() >= pct)
    y = d["actual_class"].astype(int).to_numpy()
    P = d[["p_down", "p_side", "p_up"]].to_numpy()
    base = np.bincount(y, minlength=3) / len(y)
    top_class_acc = float((P.argmax(1) == y).mean())
    out = {"sessions": int(len(d)), "period": f"{d['date'].iloc[0].date()} to {d['date'].iloc[-1].date()}",
           "share_up_ge_X": float(base[2]), "share_down_ge_X": float(base[0]), "share_within_X": float(base[1]),
           "direction_accuracy": float(d["correct"].mean()), "always_up": float(d["actual_up"].mean()),
           "direction_accuracy_on_days_moving_ge_X": float(d.loc[thr_moved, "correct"].mean()) if thr_moved.any() else None,
           "days_moving_ge_X": int(thr_moved.sum()),
           "three_way_accuracy": top_class_acc, "three_way_always_most_common": float(base.max()),
           "median_abs_error_points": float((d["expected_points"] - d["actual_points"]).abs().median()),
           "median_abs_move_points": float(d["actual_points"].abs().median()),
           "range80_coverage": float(((np.log1p(d["actual_pct"]) >= d["lo"]) & (np.log1p(d["actual_pct"]) <= d["hi"])).mean())}
    for name, m in (("dev_2017_2022", d["date"] <= DEV_END), ("confirm_2023_on", d["date"] > DEV_END)):
        out[name] = {"sessions": int(m.sum()), "direction_accuracy": float(d.loc[m, "correct"].mean()),
                     "always_up": float(d.loc[m, "actual_up"].mean())}
    if d["ret_oc"].notna().any():
        m = d["ret_oc"].notna()
        out["open_to_close_direction_accuracy"] = float((d.loc[m, "call_up"] == (d.loc[m, "ret_oc"] > 0)).mean())
    if placebo_acc is not None:
        out["placebo_direction_accuracy"] = placebo_acc
    return out


def run_backtest(inst: Instrument, points=None, pct=None, timing="pre_open", placebo=True, examples=6,
                 out_dir="reports_lab", verbose=True) -> dict:
    data_dir, notes = prepare(inst)
    cfg = make_config(inst, data_dir, points, pct, timing)
    thr = threshold_text(points, pct)
    if verbose:
        print(f"[Lab] {inst.name} ({inst.exchange}, {inst.ticker}) - threshold {thr}, forecast {timing}")
    b = Brain(cfg, verbose=False)
    out = b.run(label=f"lab-backtest-{inst.key}", mode="final")
    d = predictions_frame(b, out["results"][1])
    b.finish({"lab": inst.key, "threshold": thr, "timing": timing})
    placebo_acc = None
    if placebo:
        pb = Brain(cfg, verbose=False)
        lab = pb.labels[1]; valid = lab["cls"] >= 0
        s = lab.loc[valid, "cls"].to_numpy().copy(); np.random.default_rng(12345).shuffle(s); lab.loc[valid, "cls"] = s
        po = pb.run(label=f"lab-placebo-{inst.key}", mode="final"); pb.finish({"lab_placebo": inst.key})
        placebo_acc = float(predictions_frame(pb, po["results"][1])["correct"].mean())
    summ = summarise(d, points, pct, placebo_acc)
    summ["data_notes"] = notes + b.data_notes
    summ["name_exchange"] = [inst.name, inst.exchange]
    by_year = d.groupby(d["date"].dt.year).agg(sessions=("correct", "size"), tool_accuracy=("correct", "mean"),
                                               always_up=("actual_up", "mean"))
    rel = reliability_table(d.rename(columns={}))

    # reasoned examples: the last sessions plus the biggest moves of the confirmation period
    led = b._ledger
    led.flush()
    closes = b.market["close"]
    pick = list(d.tail(3).index) + list(d[d["date"] > DEV_END]["actual_points"].abs().nlargest(examples - 3).index)
    cards = []
    for i in sorted(set(pick)):
        row = d.loc[i]; date = pd.Timestamp(row["date"])
        payload = led.prediction(out["meta"]["run_id"], date.date().isoformat(), 1)
        hist = d[d["date"] < date]        # only predictions already scored by the time this forecast was made
        r = build_reasoning(inst, date, float(row["close"]), payload, b.X.loc[date], thr, hist, closes, timing,
                            upcoming_events(date, 10))
        amt = f"{abs(row['actual_points']):,.1f} points" if inst.kind == "index" else f"₹{abs(row['actual_points']):,.2f}"
        verdict = (f"<p><b>What actually happened:</b> it went {'UP' if row['actual_points'] > 0 else 'DOWN'} {amt} "
                   f"({row['actual_pct']:+.2%}) - our up/down call was "
                   f"{'<span class=ok>RIGHT ✅</span>' if row['correct'] else '<span class=bad>WRONG ❌</span>'}.</p>")
        cards.append(f"<div class='card'>{H.two_versions(r)}{verdict}</div>")

    # live-style forecast for the next session after the last available close
    last_date = b.dates[-1]
    last_payload = led.prediction(out["meta"]["run_id"], last_date.date().isoformat(), 1)
    next_card = ""
    if last_payload:
        r = build_reasoning(inst, last_date, float(closes.iloc[-1]), last_payload, b.X.loc[last_date], thr, d, closes,
                            timing, upcoming_events(last_date, 10))
        next_card = f"<div class='card'>{H.two_versions(r)}<p class='muted'>Outcome not known yet.</p></div>"
        summ["next_session_forecast"] = {k: v for k, v in r.items() if k != "markdown"}

    # charts (skipped where matplotlib is unavailable)
    year_chart = cal_chart = ""
    if H.plt is not None:
        fig, ax = H.plt.subplots(figsize=(9, 3))
        ax.bar(by_year.index - 0.2, 100 * by_year["tool_accuracy"], 0.4, label="tool", color="#2f6fdb")
        ax.bar(by_year.index + 0.2, 100 * by_year["always_up"], 0.4, label="always up", color="#c9ced6")
        ax.axhline(50, color="#9aa5b1", lw=0.8, ls="--"); ax.set_ylim(35, 80); ax.legend(frameon=False, fontsize=8)
        ax.set_title("Next-session direction accuracy by year", loc="left", fontsize=10)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        year_chart = H.fig_b64(fig)
        fig, ax = H.plt.subplots(figsize=(4.2, 3.4))
        bins = np.quantile(d["p_up"], np.linspace(0, 1, 7)); idx = np.clip(np.digitize(d["p_up"], bins[1:-1]), 0, 5)
        xs = [d["p_up"][idx == k].mean() for k in range(6)]; ys = [(d["actual_class"][idx == k] == 2).mean() for k in range(6)]
        ax.plot(xs, ys, "o-", color="#2f6fdb"); lim = [min(xs + ys) - .02, max(xs + ys) + .02]; ax.plot(lim, lim, "--", color="#9aa5b1")
        ax.set_xlabel(f"predicted P(up {thr}+)", fontsize=8); ax.set_ylabel("observed share", fontsize=8)
        ax.set_title("Calibration", loc="left", fontsize=10)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        cal_chart = H.fig_b64(fig)


    s = summ
    key_rows = pd.DataFrame({
        "value": [s["period"], s["sessions"], f"{s['share_up_ge_X']:.1%} / {s['share_down_ge_X']:.1%} / {s['share_within_X']:.1%}",
                  f"{s['direction_accuracy']:.1%}", f"{s['always_up']:.1%}",
                  f"{s['direction_accuracy_on_days_moving_ge_X']:.1%} ({s['days_moving_ge_X']} days)" if s['direction_accuracy_on_days_moving_ge_X'] is not None else "n/a",
                  f"{s['three_way_accuracy']:.1%} (always picking the most common: {s['three_way_always_most_common']:.1%})",
                  f"{s['dev_2017_2022']['direction_accuracy']:.1%} vs {s['dev_2017_2022']['always_up']:.1%}",
                  f"{s['confirm_2023_on']['direction_accuracy']:.1%} vs {s['confirm_2023_on']['always_up']:.1%}",
                  f"{s.get('open_to_close_direction_accuracy', float('nan')):.1%}",
                  f"{s['median_abs_error_points']:,.1f} (typical move {s['median_abs_move_points']:,.1f})",
                  f"{s['range80_coverage']:.1%}",
                  f"{s['placebo_direction_accuracy']:.1%}" if placebo_acc is not None else "not run"]},
        index=["Period", "Sessions predicted", f"Share of days: up {thr}+ / down {thr}+ / within",
               "Direction accuracy (all days)", "Always-up baseline", f"Direction accuracy on days moving {thr}+",
               "Three-way accuracy (up/down/within)", "2017-2022: tool vs always-up", "2023 onward: tool vs always-up",
               "Open-to-close direction accuracy", "Median error of expected close, points", "80% range coverage",
               "Placebo (trained on shuffled answers)"])
    key_rows.index.name = "Measure"
    body = [f"<h1>Prediction Lab: {inst.name} ({inst.exchange})</h1>",
            f"<div class='sub'>Ticker {inst.ticker} · threshold {thr} · forecast {timing.replace('_', ' ')} · walk-forward, no look-ahead · "
            f"research and paper testing only</div>"]
    for n in summ["data_notes"][:3]:
        body.append(f"<div class='banner'>{H.html.escape(n)}</div>")
    body += ["<h2>Next-session forecast (from the latest close)</h2>", next_card,
             "<h2>How well it worked over the test period</h2>", H.table(key_rows),
             "<h2>By year</h2>", year_chart, H.table(by_year, {"tool_accuracy": "{:.1%}", "always_up": "{:.1%}"}),
             "<h2>Reliability by confidence (direction calls)</h2>",
             H.table(rel, {"accuracy": "{:.1%}"}) if not rel.empty else "", cal_chart,
             "<h2>Examples with full reasoning (each made before the outcome; reliability uses earlier days only)</h2>",
             *cards]
    out_p = Path(out_dir); out_p.mkdir(parents=True, exist_ok=True)
    tag = f"{inst.key}_{thr.replace(' ', '').replace('%', 'pct')}_{timing}"
    rp = out_p / f"lab_{tag}.html"
    rp.write_text(H.page(f"Prediction Lab {inst.name}", "".join(body)), encoding="utf-8")
    d.to_csv(out_p / f"lab_{tag}_predictions.csv", index=False)
    (out_p / f"lab_{tag}_summary.json").write_text(json.dumps(summ, indent=1, default=str))
    from .calibrate import fit_from_files       # strong-call cut-offs, move-size ladder, 80/90% ranges
    summ["calibration"] = fit_from_files(out_p, f"lab_{tag}", points, pct)
    try:                                        # 10-year paper-trade test of these calls, after charges
        from .strategy import run as run_strategy
        st = run_strategy(f"lab_{tag}", inst.key, timing, out_p)
        summ["strategy_verdict"] = st.get("verdict")
    except Exception as e:
        summ["strategy_verdict"] = {"level": "error", "text": str(e)}
    if verbose:
        print(f"  direction accuracy {s['direction_accuracy']:.1%} vs always-up {s['always_up']:.1%}; "
              f"2023+ {s['confirm_2023_on']['direction_accuracy']:.1%}; placebo {placebo_acc}")
        print(f"  report: {rp}")
    return {"summary": summ, "report": str(rp), "predictions": d}
