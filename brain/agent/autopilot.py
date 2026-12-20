"""Autopilot agent: the daily cycle, run after the market close (e.g. 20:00 IST).

  1. Check data freshness
  2. Score past forecasts whose outcomes have now arrived (forward test)
  3. Validate on history + forecast the next sessions (one causal pass)
  4. Write a plain-language briefing (Markdown) and an HTML report
"""
from __future__ import annotations

from pathlib import Path

from ..config import BrainConfig
from . import tools


def _pct(x):
    return "n/a" if x is None else f"{x:+.2%}"


def briefing_markdown(status: dict, cycle: dict, record: dict) -> str:
    L = []
    L.append(f"# Market Brain briefing: forecast after the close of {cycle['asof']}\n")
    if status.get("synthetic"):
        L.append("> **SYNTHETIC DATA**: demo only, says nothing about the real market.\n")
    if status.get("stale"):
        L.append(f"> **Data may be stale**: last row is {status['calendar_days_since_last_row']} calendar days old. "
                 "Update the data folder before relying on this forecast.\n")
    L.append("## Forecast\n")
    L.append("| Horizon | Up | Sideways | Down | Signal | Expected | 80% range | Model status |")
    L.append("|---|---|---|---|---|---|---|---|")
    for h, f in cycle["forecasts"].items():
        lo, hi = f["range_80pct"]
        L.append(f"| {h} session(s) | {f['p_up']:.0%} | {f['p_sideways']:.0%} | {f['p_down']:.0%} | **{f['signal']}** | "
                 f"{_pct(f['expected_return'])} | {_pct(lo)} to {_pct(hi)} | "
                 f"{'validated' if f['model_validated'] else 'NOT validated'} |")
    f1 = next(iter(cycle["forecasts"].values()))
    L.append(f"\n**Regime:** {f1['regime']}  \n**Why (largest linear factors):** "
             + ", ".join(f"`{n}` {v:+.2f}" for n, v in f1["top_factors"]))
    if f1.get("analogues"):
        L.append("  \n**Closest historical analogues:** "
                 + ", ".join(f"{a['date']} ({a['next_return']:+.2%})" for a in f1["analogues"]))
    from ..events import upcoming_events
    import pandas as pd
    ev = upcoming_events(pd.Timestamp(cycle["asof"]))
    L.append("\n**Scheduled events in the next 10 days:** " + ("; ".join(f"{d} {n}" for d, n in ev) if ev else "none")
             + "  \n_On 2017-2026 data, sessions with a scheduled RBI/Budget/election/Fed event moved about 25% more than "
             "other sessions (0.86% vs 0.69%), but the events did not make direction more predictable. Treat them as risk flags._")
    L.append("\n## Can this forecast be trusted? (history, scored before the locked holdout)\n")
    for h, v in cycle["validation"].items():
        dm = v.get("dm_vs_base_rate") or {}
        L.append(f"- **{h}-session:** {v['status']}. Log loss {v['ensemble_log_loss']:.4f} vs base rate "
                 f"{v['base_rate_log_loss']:.4f} (DM p = {dm.get('p_value', float('nan')):.3f}); directional accuracy "
                 f"{v['directional_accuracy']:.1%} over {v['evaluated_days']} days ({v['period']}); abstained "
                 f"{v['abstain_rate']:.0%} of days.")
    L.append("\n## Forward track record (real forecasts, written before the outcome)\n")
    if cycle.get("scored_now"):
        L.append("Newly scored today: " + "; ".join(
            f"{s['asof']} {s['horizon']}d: said {s['signal']}, got {s['outcome']} {s['return']:+.2%}" for s in cycle["scored_now"]))
    for h, s in record["by_horizon"].items():
        hr = "n/a" if s["signal_hit_rate"] is None else f"{s['signal_hit_rate']:.0%}"
        ll = "n/a" if s["mean_log_loss"] is None else f"{s['mean_log_loss']:.3f} vs base rate {s['base_rate_log_loss']:.3f}"
        L.append(f"- **{h}-session:** {s['forecasts']} forecasts, {s['scored']} scored; log loss {ll}; "
                 f"signals taken {s['signals_taken']}, hit rate {hr}")
    if record.get("note"):
        L.append(f"\n_{record['note']}_")
    L.append(f"\nFull report: `{cycle['report']}`\n")
    L.append("---\nResearch and simulation output only; not investment advice.")
    return "\n".join(L)


def run_daily(cfg: BrainConfig, force=False, out_dir="briefings", verbose=True) -> dict:
    say = print if verbose else (lambda *a, **k: None)
    say("[Autopilot] 1/4 checking data ...")
    status = tools.data_status(cfg)
    say(f"            {status['rows']} rows, last {status['last_date']}" + ("  (STALE)" if status["stale"] else ""))
    say("[Autopilot] 2-3/4 scoring past forecasts, validating on history, forecasting ...")
    cycle = tools.validate_and_forecast(cfg, force=force, verbose=False)
    if cycle.get("reused_previous_cycle"):
        say("            data unchanged since last cycle: reused it (use --force to re-run)")
    for s in cycle.get("scored_now", []):
        say(f"            scored {s['asof']} {s['horizon']}d: {s['signal']} -> {s['outcome']} {s['return']:+.2%}")
    record = tools.forward_track_record(cfg)
    say("[Autopilot] 4/4 writing briefing ...")
    md = briefing_markdown(status, cycle, record)
    p = Path(out_dir); p.mkdir(parents=True, exist_ok=True)
    path = p / f"briefing_{cycle['asof']}.md"
    path.write_text(md, encoding="utf-8")
    say("\n" + md + f"\n\nBriefing saved: {path}")
    return {"briefing": str(path), "cycle": cycle, "record": record}
