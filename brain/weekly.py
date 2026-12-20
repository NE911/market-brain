"""Weekly report (prediction only): what was called this week, what happened, accuracy so far, next week's events."""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

IST = timezone(timedelta(hours=5, minutes=30))


def build(review: list[dict], latest: list[dict], guesses: list[dict] | None = None, today: date | None = None) -> dict:
    today = today or datetime.now(IST).date()
    start = today - timedelta(days=7)
    wk = [r for r in review if r.get("asof") and start.isoformat() <= r["asof"] < today.isoformat()]
    done = [r for r in wk if r.get("right") is not None]
    right = sum(1 for r in done if r["right"])
    strong = [r for r in done if r.get("strong")]
    alltime = [r for r in review if r.get("right") is not None]
    by_name: dict = {}
    for r in done:
        b = by_name.setdefault(r["name"], {"n": 0, "right": 0})
        b["n"] += 1; b["right"] += int(r["right"])
    best = sorted(by_name.items(), key=lambda kv: (-kv[1]["right"] / kv[1]["n"], -kv[1]["n"]))
    mine = [g for g in (guesses or []) if g.get("right") is not None and start.isoformat() <= g["asof"] < today.isoformat()]
    try:
        from .events import upcoming_events
        events = upcoming_events(pd.Timestamp(today), 7)
    except Exception:
        events = []
    calls_now = [{"name": d["name"], "mood": d["mood"], "p_up": d["p_up"], "p_down": d["p_down"],
                  "strong": bool((d.get("extras") or {}).get("strong"))} for d in latest]
    return {"week": f"{start.isoformat()} to {(today - timedelta(days=1)).isoformat()}", "made": today.isoformat(),
            "calls": len(wk), "checked": len(done), "right": right, "accuracy": right / len(done) if done else None,
            "strong_checked": len(strong), "strong_right": sum(1 for r in strong if r["right"]),
            "alltime_checked": len(alltime), "alltime_accuracy": (sum(1 for r in alltime if r["right"]) / len(alltime)) if alltime else None,
            "by_name": [{"name": k, **v} for k, v in best], "my_checked": len(mine), "my_right": sum(1 for g in mine if g["right"]),
            "events": [str(e) for e in events][:8], "next_calls": calls_now}


def text(rep: dict) -> tuple[str, str]:
    acc = f"{rep['accuracy']:.0%}" if rep["accuracy"] is not None else "–"
    lines = [f"*Market Brain weekly* ({rep['week']})",
             f"Calls checked: {rep['checked']} · right: {rep['right']} ({acc})"]
    if rep["strong_checked"]:
        lines.append(f"⭐ Strong calls: {rep['strong_right']} of {rep['strong_checked']} right")
    if rep["my_checked"]:
        lines.append(f"Your own guesses: {rep['my_right']} of {rep['my_checked']} right")
    if rep["alltime_accuracy"] is not None:
        lines.append(f"Since the start: {rep['alltime_accuracy']:.0%} right over {rep['alltime_checked']} calls")
    for b in rep["by_name"][:5]:
        lines.append(f"• {b['name']}: {b['right']}/{b['n']}")
    if rep["events"]:
        lines.append("Next week: " + "; ".join(rep["events"][:4]))
    lines.append("Research & paper testing only - not advice.")
    return "Market Brain weekly report", "\n".join(lines)


def save(rep: dict) -> Path:
    p = Path("state/weekly"); p.mkdir(parents=True, exist_ok=True)
    f = p / f"weekly_{rep['made']}.json"; f.write_text(json.dumps(rep, indent=1, default=str))
    (p / "latest.json").write_text(json.dumps(rep, indent=1, default=str))
    return f
