"""Agent tools: every fact the agent states comes from one of these functions.

Each tool returns a JSON-serialisable dict, so the same functions serve the
autopilot, the CLI and the conversational (LLM) agent.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..agents import GovernanceAgent, LedgerAgent
from ..config import BrainConfig
from ..data import load_market
from ..evaluation import diebold_mariano, evaluate, logloss
from ..events import events_table
from ..features import build_labels
from .journal import ForwardJournal


def _state_path(cfg):
    return Path(cfg.ledger_path).parent / "agent_state.json"


def _load_state(cfg) -> dict:
    p = _state_path(cfg)
    return json.loads(p.read_text()) if p.exists() else {}


def _save_state(cfg, st):
    p = _state_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(st, indent=2, default=str))


def _cfg_hash(cfg) -> str:
    return hashlib.sha1(json.dumps(cfg.to_dict(), sort_keys=True, default=str).encode()).hexdigest()[:10]


def _clean(o):
    """Make numpy / pandas values JSON friendly."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 5)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (pd.Timestamp,)):
        return o.date().isoformat()
    return o


# ----------------------------------------------------------------------------- tools

def data_status(cfg: BrainConfig) -> dict:
    """What data is available, how fresh it is, what is missing."""
    m, notes = load_market(cfg)
    last = m.index[-1]
    age = (pd.Timestamp.today().normalize() - last).days
    return {"rows": len(m), "first_date": m.index[0].date().isoformat(), "last_date": last.date().isoformat(),
            "calendar_days_since_last_row": age, "stale": age > 4,
            "series": notes, "last_close": round(float(m["close"].iloc[-1]), 2),
            "synthetic": (Path(cfg.data_dir) / "SYNTHETIC_DATA_README.txt").exists()}


def validate_and_forecast(cfg: BrainConfig, force: bool = False, report_dir: str = "reports", verbose=False) -> dict:
    """The main cycle. One causal pass over all data gives both:
       * the HISTORICAL validation (scored only on rows before the locked holdout), and
       * the FUTURE forecast after the latest close (written to the forward journal).
    Skips the heavy pass when data and config are unchanged since the last cycle.
    """
    from ..brain import Brain
    from ..report import write_report

    m, notes = load_market(cfg)
    last = m.index[-1].date().isoformat()
    key = f"{last}|{_cfg_hash(cfg)}"
    st = _load_state(cfg)
    journal = ForwardJournal(cfg.ledger_path)
    labels = build_labels(m["close"], cfg.horizons, cfg.sideways_k)
    scored = journal.score(m["close"], labels)
    if not force and st.get("key") == key:
        st["scored_now"] = scored
        st["reused_previous_cycle"] = True
        return st

    t0 = time.time()
    brain = Brain(cfg, market=m, verbose=verbose)
    brain.data_notes = notes
    out = brain.run(label="agent-cycle", mode="live")
    n = len(m)
    research_end = n - cfg.holdout_days               # holdout stays out of the validation numbers
    hist = {}
    for h, r in out["results"].items():
        pos = m.index.get_indexer(r["date"])
        rr = r[pos + h < research_end].copy()
        hist[h] = rr
    evals = {h: evaluate(r, cfg.experts, cfg.cost_bps, out["meta"]["n_trials"]) for h, r in hist.items()}

    validation = {}
    for h, ev in evals.items():
        dm = ev["dm_tests"].get("climatology", {})
        t = ev["table"]
        ok = bool(dm.get("dm_stat") is not None and dm["dm_stat"] < 0 and dm["p_value"] < 0.05
                  and t.loc["ENSEMBLE", "dir_acc"] > 0.5)
        validation[h] = {
            "validated": ok,
            "status": "VALIDATED: significantly better than the base rate on history"
            if ok else "NOT VALIDATED: no significant edge over the base rate; treat forecasts as experimental",
            "period": f"{hist[h]['date'].iloc[0].date()} to {hist[h]['date'].iloc[-1].date()}",
            "evaluated_days": ev["n"],
            "ensemble_log_loss": t.loc["ENSEMBLE", "log_loss"], "base_rate_log_loss": t.loc["climatology", "log_loss"],
            "directional_accuracy": t.loc["ENSEMBLE", "dir_acc"],
            "dm_vs_base_rate": dm, "dm_vs_logistic": ev["dm_tests"].get("logistic"),
            "abstain_rate": ev["abstain_rate"], "range_coverage_80pct": ev["range_coverage"],
            "skill_by_regime_pct": ev["by_regime"]["skill_%"].round(2).to_dict(),
        }
        if "strategy" in ev:
            s = ev["strategy"]
            validation[h]["simulated_signal"] = {"sharpe_after_costs": s["sharpe"], "buy_hold_sharpe": s["buyhold_sharpe"],
                                                 "deflated_sharpe_prob": s["deflated_sharpe_prob"], "trials": s["n_trials"]}

    led = brain._ledger
    led.flush()
    run_id = out["meta"]["run_id"]
    forecasts = {}
    for h in cfg.horizons:
        p = led.prediction(run_id, last, h)
        row = out["results"][h].iloc[-1]
        p["base_rate"] = [round(float(x), 4) for x in row["p_clim"]]
        wrote = journal.record(last, h, run_id, validation[h]["validated"], p)
        forecasts[h] = {"asof_close": last, "horizon_sessions": h, "p_up": p["p_up"], "p_sideways": p["p_side"],
                        "p_down": p["p_down"], "signal": p["signal"], "confidence": p["confidence"],
                        "reason": p["reason"], "expected_return": p["expected_return"], "range_80pct": p["range"],
                        "regime": p["regime"], "top_factors": p["top_factors"], "analogues": p.get("analogs", []),
                        "expert_weights": p["weights"], "trace": p["trace"],
                        "model_validated": validation[h]["validated"], "journal_written": wrote}
    brain.finish(_clean({"agent_cycle": True, "validation": validation}))
    synthetic = (Path(cfg.data_dir) / "SYNTHETIC_DATA_README.txt").exists()
    report = write_report(Path(report_dir) / f"agent_report_{last}.html", brain,
                          {"results": hist, "meta": {**out["meta"], "mode": "agent (history scored before holdout)"}},
                          evals, {"payload": led.prediction(run_id, last, cfg.horizons[0]), "date": last, "h": cfg.horizons[0]},
                          synthetic)
    st = _clean({"key": key, "run_id": run_id, "asof": last, "validation": validation, "forecasts": forecasts,
                 "report": str(report), "seconds": round(time.time() - t0, 1), "scored_now": scored,
                 "reused_previous_cycle": False, "synthetic_data": synthetic})
    _save_state(cfg, st)
    return st


def latest_forecast(cfg: BrainConfig) -> dict:
    st = _load_state(cfg)
    if not st:
        return {"error": "No forecast yet. Run validate_and_forecast first."}
    return {"asof": st["asof"], "forecasts": st["forecasts"],
            "validation_status": {h: v["status"] for h, v in st["validation"].items()},
            "synthetic_data": st.get("synthetic_data")}


def historical_validation(cfg: BrainConfig) -> dict:
    st = _load_state(cfg)
    if not st:
        return {"error": "No validation yet. Run validate_and_forecast first."}
    return {"asof": st["asof"], "run_id": st["run_id"], "validation": st["validation"], "report": st["report"],
            "note": "History is scored only on days before the locked holdout (last "
                    f"{cfg.holdout_days} sessions) to keep a clean final test."}


def replay(cfg: BrainConfig, date: str, horizon: int | None = None, run_id: str | None = None) -> dict:
    led = LedgerAgent(cfg.ledger_path)
    run = run_id or _load_state(cfg).get("run_id") or led.latest_run()
    if not run:
        return {"error": "No runs in the ledger."}
    h = horizon or cfg.horizons[0]
    d = led.nearest_date(run, date, h)
    if not d:
        return {"error": f"No prediction on or before {date}."}
    p, o = led.prediction(run, d, h), led.outcome(run, d, h)
    after = led.db.execute("SELECT payload FROM predictions WHERE run_id=? AND horizon=? AND asof>? ORDER BY asof LIMIT 20",
                           (run, h, d)).fetchall()
    adapted = None
    if after:
        w1 = json.loads(after[-1][0])["weights"]
        adapted = {k: [p["weights"][k], w1[k]] for k in p["weights"]}
    return _clean({"requested_date": date, "prediction_date": d, "horizon": h, "run_id": run,
                   "what_it_knew": {"close": p["close"], "regime": p["regime"], "daily_vol": p["volatility_daily"]},
                   "what_it_predicted": {k: p[k] for k in ("p_up", "p_side", "p_down", "signal", "confidence", "reason",
                                                            "expected_return", "range")},
                   "why": {"top_factors": p["top_factors"], "analogues": p.get("analogs"), "expert_weights": p["weights"]},
                   "what_happened": o or "outcome not known within this run",
                   "weights_next_20_sessions": adapted, "trace": p["trace"]})


def forward_track_record(cfg: BrainConfig, last: int = 10) -> dict:
    return _clean(ForwardJournal(cfg.ledger_path).track_record(last))


def list_runs(cfg: BrainConfig) -> dict:
    led = LedgerAgent(cfg.ledger_path)
    return {"runs": [{"run_id": r[0], "label": r[1], "holdout_flag": r[3], "status": r[4]} for r in led.runs()],
            "trials_logged": led.n_trials(), "holdout_touches": led.holdout_touches()}


def compare_runs(cfg: BrainConfig, champion: str, challenger: str, horizon: int = 1) -> dict:
    led = LedgerAgent(cfg.ledger_path)
    q = "SELECT asof, json_extract(payload,'$.log_loss') FROM outcomes WHERE run_id=? AND horizon=?"
    a = dict(led.db.execute(q, (champion, horizon)).fetchall())
    b = dict(led.db.execute(q, (challenger, horizon)).fetchall())
    common = sorted(set(a) & set(b))
    if len(common) < 30:
        return {"error": f"only {len(common)} overlapping matured predictions"}
    res = GovernanceAgent(led).compare(np.array([a[d] for d in common]), np.array([b[d] for d in common]), horizon)
    return _clean({"common_predictions": len(common), **res})


def ablate_feature_group(cfg: BrainConfig, group: str) -> dict:
    """Slow (two full runs). Tests whether a feature group adds information."""
    from ..brain import Brain
    if group not in cfg.feature_groups + ["structure"]:
        return {"error": f"unknown group {group}"}
    with_g = cfg.feature_groups if group in cfg.feature_groups else cfg.feature_groups + [group]
    without = [g for g in with_g if g != group]
    lls = {}
    for name, groups in (("with", with_g), ("without", without)):
        b = Brain(replace(cfg, feature_groups=groups), verbose=False)
        out = b.run(label=f"ablate-{group}-{name}", mode="research")
        b.finish({"ablation": group, "variant": name})
        r = out["results"][cfg.horizons[0]]
        r = r[r["y"] >= 0]
        lls[name] = logloss(np.stack(r["p"]), r["y"].to_numpy().astype(int))
    s, p = diebold_mariano(lls["with"], lls["without"], cfg.horizons[0])
    return _clean({"group": group, "log_loss_with": lls["with"].mean(), "log_loss_without": lls["without"].mean(),
                   "dm_stat": s, "p_value": p,
                   "verdict": "adds significant information" if s < 0 and p < 0.05 else "no significant evidence it helps"})


def market_structure_events(cfg: BrainConfig) -> dict:
    return {"events": events_table().to_dict(orient="records")}


def verify_integrity(cfg: BrainConfig) -> dict:
    return {"ledger": LedgerAgent(cfg.ledger_path).verify(), "forward_journal": ForwardJournal(cfg.ledger_path).verify()}


def lab_backtest_summary(cfg: BrainConfig, symbol: str, exchange: str = "NSE", points: float | None = 5,
                         pct: float | None = None, timing: str = "pre_open") -> dict:
    """Summary of an existing Prediction Lab 10-year backtest (run `lab backtest` first)."""
    from ..lab.backtest import threshold_text
    from ..lab.symbols import resolve
    inst = resolve(symbol, exchange)
    thr = threshold_text(None if pct else points, pct / 100 if pct else None).replace(" ", "").replace("%", "pct")
    p = Path("reports_lab") / f"lab_{inst.key}_{thr}_{timing}_summary.json"
    if not p.exists():
        return {"error": f"No backtest found for {inst.name} ({inst.exchange}) at that threshold. "
                         f"Run: python -m brain lab backtest \"{symbol}\" --exchange {exchange} "
                         + (f"--pct {pct}" if pct else f"--points {points}")}
    return json.loads(p.read_text())


def lab_predict(cfg: BrainConfig, symbol: str, exchange: str = "NSE", points: float | None = 5,
                pct: float | None = None, timing: str = "pre_open", fetch_latest: bool = True) -> dict:
    """Forecast the next session for any NSE/BSE index or stock, with reasoning (also logs it to the forward journal)."""
    from ..lab.daily import run_daily
    res = run_daily([symbol], exchange, None if pct else points, pct / 100 if pct else None, timing,
                    fetch_latest=fetch_latest, verbose=False)
    return res


# Registry used by the conversational agent -------------------------------------------
TOOL_SPECS = [
    ("data_status", data_status, "Check which data files are loaded, the latest date and whether data is stale.", {}),
    ("validate_and_forecast", validate_and_forecast,
     "Run the full cycle: historical walk-forward validation + forecast after the latest close (writes the forward "
     "journal and an HTML report). Takes a few minutes the first time; reuses results if data is unchanged.",
     {"force": {"type": "boolean", "description": "Re-run even if data and config are unchanged"}}),
    ("latest_forecast", latest_forecast, "Return the most recent future forecast and whether the model is validated.", {}),
    ("historical_validation", historical_validation,
     "Return how the model performed on history vs baselines, by regime, with significance tests.", {}),
    ("replay", replay, "What the Brain knew, predicted and why on a historical date, and what actually happened.",
     {"date": {"type": "string", "description": "YYYY-MM-DD"},
      "horizon": {"type": "integer", "description": "1 or 5 (sessions)"}}),
    ("forward_track_record", forward_track_record,
     "Scores of real forecasts written before outcomes were known (the genuine forward test).",
     {"last": {"type": "integer", "description": "How many recent forecasts to list"}}),
    ("list_runs", list_runs, "List logged runs, number of trials and holdout touches.", {}),
    ("compare_runs", compare_runs, "Governance test: is a challenger run significantly better than the champion?",
     {"champion": {"type": "string"}, "challenger": {"type": "string"}, "horizon": {"type": "integer"}}),
    ("ablate_feature_group", ablate_feature_group,
     "SLOW (two full runs). Test whether a feature group (technical, volatility, global, flows, psychology, calendar, "
     "structure) adds information.", {"group": {"type": "string"}}),
    ("market_structure_events", market_structure_events, "List SEBI/NSE rule changes the model accounts for.", {}),
    ("verify_integrity", verify_integrity, "Check the hash chains of the ledger and forward journal.", {}),
    ("lab_predict", lab_predict,
     "Prediction Lab: forecast the next session for any NSE/BSE index or stock (e.g. 'nifty 50', 'sensex', "
     "'tata motors', 'RELIANCE') as P(up >= X), P(down >= X), P(within X), with plain-language reasoning, "
     "and record it in the forward journal. Takes ~1-2 minutes per symbol.",
     {"symbol": {"type": "string"}, "exchange": {"type": "string", "enum": ["NSE", "BSE"]},
      "points": {"type": "number", "description": "threshold in points (default 5)"},
      "pct": {"type": "number", "description": "threshold in percent instead of points, e.g. 2"},
      "timing": {"type": "string", "enum": ["pre_open", "after_close"]}}),
    ("lab_backtest_summary", lab_backtest_summary,
     "Prediction Lab: how well the tool worked over 10 years for a symbol and threshold (accuracy vs always-up, "
     "by period, placebo, calibration).",
     {"symbol": {"type": "string"}, "exchange": {"type": "string", "enum": ["NSE", "BSE"]},
      "points": {"type": "number"}, "pct": {"type": "number"}, "timing": {"type": "string", "enum": ["pre_open", "after_close"]}}),
]
REQUIRED = {"replay": ["date"], "compare_runs": ["champion", "challenger"], "ablate_feature_group": ["group"],
            "lab_predict": ["symbol"], "lab_backtest_summary": ["symbol"]}


def anthropic_tools():
    return [{"name": n, "description": d,
             "input_schema": {"type": "object", "properties": props, "required": REQUIRED.get(n, [])}}
            for n, _, d, props in TOOL_SPECS]


def dispatch(cfg: BrainConfig, name: str, args: dict) -> dict:
    fn = {n: f for n, f, _, _ in TOOL_SPECS}.get(name)
    if fn is None:
        return {"error": f"unknown tool {name}"}
    try:
        return _clean(fn(cfg, **(args or {})))
    except Exception as e:  # surface errors to the agent instead of crashing
        return {"error": f"{type(e).__name__}: {e}"}
