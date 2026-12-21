"""Five-day live test cycle: forecast before the open, then score, learn and retrain after the close.

    python -m brain lab cycle morning <bars.json>   # 08:30-09:10 IST: merge bars incl. today's Asian opens, lock forecasts
    python -m brain lab cycle evening <bars.json>   # after 15:30 IST: merge closes, score, retrain, learn, write review

Morning forecasts are written to the hash-chained journals (first write wins, before the market opens).
The evening run retrains every model on data including today (record=False, so it can't overwrite the
next morning's locked forecast), scores whatever has an outcome, updates the self-learning profiles and
writes reports_live/<date>_review.md: every live call vs what happened, with likely reasons.
"""
from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import refresh as RF

LIVE = Path("reports_live")


def _settings() -> dict:
    return json.loads(Path("state/settings.json").read_text())


def _items() -> list[str]:
    from ..web.server import watch_items
    return watch_items(_settings())


def market_open_today(now: datetime | None = None) -> bool:
    """False on weekends and NSE/BSE trading holidays: the cycle then does nothing."""
    from .asia import NSE_HOLIDAYS
    d = pd.Timestamp((now or datetime.now(timezone.utc)).astimezone(timezone(pd.Timedelta(hours=5, minutes=30))).date())
    return d.weekday() < 5 and d not in NSE_HOLIDAYS


def morning(bars: str | None = None, news: bool = True) -> dict:
    if not market_open_today():
        return {"phase": "morning", "skipped": "market closed today (weekend or NSE/BSE holiday)"}
    t0 = time.time()
    online = bars in (None, "", "online")
    merged = {} if online else RF.merge_json(Path(bars).read_text(), keep_today=RF.ASIA)
    from .daily import run_daily
    res = run_daily(_items(), "NSE", None, None, "pre_open", fetch_latest=online, verbose=False, news=news, record=True)
    LIVE.mkdir(exist_ok=True)
    day = datetime.now(timezone.utc).astimezone().date().isoformat()
    rows = []
    locked = {(r["key"], r["asof"]) for r in _journal_rows() if r["timing"] == "pre_open"}
    for d in res["details"]:
        rows.append({"name": d.get("name"), "key": d.get("key"), "mood": d.get("mood"), "p_up": d.get("p_up"),
                     "p_down": d.get("p_down"), "locked": (d.get("key"), d.get("asof")) in locked, "asof": d.get("asof")})
    out = {"phase": "morning", "ran_at": datetime.now(timezone.utc).isoformat(), "seconds": round(time.time() - t0),
           "data": {k: v for k, v in merged.items() if k in RF.ASIA or k in ("^NSEI", "^BSESN")}, "forecasts": rows,
           "skipped": res.get("skipped")}
    (LIVE / f"{day}_morning.json").write_text(json.dumps(out, indent=1, default=str))
    to_cloud()
    return out


def _journal_rows() -> list[dict]:
    out = []
    for f in sorted(Path("ledger_lab").glob("*_journal.sqlite")):
        db = sqlite3.connect(f)
        q = ("SELECT f.asof, f.payload, o.payload FROM forward_forecasts f LEFT JOIN forward_outcomes o "
             "ON f.asof=o.asof AND f.horizon=o.horizon WHERE f.horizon=1 ORDER BY f.asof")
        for asof, fp, op in db.execute(q):
            p = json.loads(fp); o = json.loads(op) if op else None
            out.append({"file": f.name, "key": p.get("key"), "name": p.get("symbol_name"), "kind": p.get("kind"),
                        "asof": asof, "p_up": p["p_up"], "p_down": p["p_down"], "signal": p.get("signal"),
                        "close": p.get("close"), "expected_return": p.get("expected_return"), "regime": p.get("regime"),
                        "timing": p.get("timing"), "outcome": o})
        db.close()
    return out


def live_frame() -> pd.DataFrame:
    """Scored live forecasts as a frame shaped like the walk-forward predictions files."""
    rows = []
    for r in _journal_rows():
        o = r["outcome"]
        if not o or r["timing"] != "pre_open":
            continue
        ret = float(o["return"]); close = float(r["close"])
        rows.append({"key": r["key"], "name": r["name"], "kind": r["kind"], "date": pd.Timestamp(r["asof"]),
                     "p_up": r["p_up"], "p_down": r["p_down"], "signal": r["signal"], "regime": r["regime"],
                     "close": close, "actual_points": close * (np.exp(ret) - 1), "actual_pct": np.exp(ret) - 1,
                     "correct": int((r["p_up"] >= r["p_down"]) == (ret > 0)),
                     "expected_points": close * (np.exp(r["expected_return"]) - 1) if r.get("expected_return") is not None else np.nan,
                     "session": pd.Timestamp(o["realised_on"])})
    return pd.DataFrame(rows)


def evening(bars: str | None = None, news: bool = False) -> dict:
    """bars: a browser-made JSON file, or None/'online' to download the data directly (PC or GitHub)."""
    if not market_open_today():
        return {"phase": "evening", "skipped": "market closed today (weekend or NSE/BSE holiday)"}
    t0 = time.time()
    online = bars in (None, "", "online")
    merged = {} if online else RF.merge_json(Path(bars).read_text(), keep_today=False)
    from .daily import run_daily
    from .. import learn as LEARN
    # 1) retrain every model on data including today and score the locked forecasts (no new lock)
    res = run_daily(_items(), "NSE", None, None, "pre_open", fetch_latest=online, verbose=False, news=news, record=False)
    # 2) evening (after-close) forecasts for the two main indices: their own journals
    try:
        run_daily(["nifty 50@NSE:5", "sensex@BSE:5"], "NSE", None, None, "after_close", fetch_latest=online,
                  verbose=False, news=False, record=True)
    except Exception as e:
        res.setdefault("notes", []).append(f"after-close run: {e}")
    _split_after_close()
    # 3) self-learning profiles (10-year replay + live rows)
    try:
        LEARN.update_all()
    except Exception as e:
        res.setdefault("notes", []).append(f"learning: {e}")
    review = write_review()
    to_cloud()
    return {"phase": "evening", "seconds": round(time.time() - t0), "scored_today": review["scored_today"],
            "live_total": review["live_total"], "review": review["path"],
            "data": {k: v for k, v in merged.items() if k in ("^NSEI", "^BSESN", "^NSEBANK")}}


def _split_after_close() -> None:
    """Keep the app's list to the watchlist's pre-open calls; after-close calls go to their own file."""
    lp = Path("state/latest.json")
    if not lp.exists():
        return
    L = json.loads(lp.read_text())
    ac = {k: v for k, v in L.items() if k.endswith("|after_close")}
    if ac:
        Path("state/latest_after_close.json").write_text(json.dumps(ac, indent=1, default=str))
        lp.write_text(json.dumps({k: v for k, v in L.items() if k not in ac}, indent=1, default=str))


def write_review() -> dict:
    from ..web import history as H
    LIVE.mkdir(exist_ok=True)
    lf = live_frame()
    day = datetime.now(timezone.utc).astimezone().date().isoformat()
    lines = [f"# Live test review, {day}", "",
             "Forecasts locked before the open (pre-open journals) vs the close-to-close result. "
             "'Right' = the side with the bigger chance matched the direction.", ""]
    today = pd.DataFrame()
    if len(lf):
        lf = lf.sort_values(["session", "key"])
        enriched = []
        for key, sub in lf.groupby("key"):
            e = H.enrich(sub.drop(columns=["session"]).reset_index(drop=True), key)
            enriched.append(e.assign(name=sub["name"].iloc[0], kind=sub["kind"].iloc[0]))
        lf = pd.concat(enriched, ignore_index=True)
        lf["reasons"] = [H.reasons_for(r) for r in lf.itertuples()]
        last = lf["session"].max()
        today = lf[lf["session"] == last]
        lines += [f"## Session {last:%a %d %b %Y}: {int(today['correct'].sum())} of {len(today)} right "
                  f"({today['correct'].mean():.0%})", "",
                  "| Instrument | Said | Chance | Most likely | Actual | Result | Likely reasons |", "|---|---|---|---|---|---|---|"]
        for r in today.itertuples():
            u = "₹" if r.kind == "stock" else ""
            said = "Up" if r.p_up >= r.p_down else "Down"
            exp = f"{u}{r.expected_points:+.1f}" if pd.notna(r.expected_points) else "–"
            why = "; ".join(H.REASONS[c][1] for c in r.reasons) or "–"
            lines.append(f"| {r.name} | {said} | {max(r.p_up, r.p_down):.0%} | {exp} | {u}{r.actual_points:+.1f} "
                         f"({r.actual_pct:+.2%}) | {'✓' if r.correct else '✗'} | {why} |")
        lines += ["", "## Live record so far", "",
                  f"{int(lf['correct'].sum())} of {len(lf)} right ({lf['correct'].mean():.0%}) over "
                  f"{lf['session'].nunique()} session(s). The 10-year replay gets about 52–64% depending on the instrument; "
                  "a handful of live days can't confirm or rule that out (each day is close to a coin flip).", ""]
        miss = lf[lf["correct"] == 0]
        if len(miss):
            cnt = pd.Series([c for cs in miss["reasons"] for c in cs]).value_counts()
            lines += ["**What came with the misses so far:** " +
                      "; ".join(f"{H.REASONS[c][1]} ({n})" for c, n in cnt.head(5).items()), ""]
    else:
        lines += ["No live forecast has an outcome yet.", ""]
    # what the tool learnt (profiles refreshed in evening())
    notes = []
    for p in sorted(Path("state").glob("learning*.json"))[:1]:
        try:
            L = json.loads(p.read_text())
            for k, v in list(L.items())[:20]:
                for les in (v.get("lessons") or [])[:2]:
                    notes.append(f"- {v.get('name', k)}: {les}")
        except Exception:
            pass
    if notes:
        lines += ["## Lessons the tool is using (60+ days, beyond 2 standard errors)", ""] + notes[:15] + [""]
    path = LIVE / f"{day}_review.md"
    path.write_text("\n".join(lines))
    return {"path": str(path), "scored_today": len(today), "live_total": int(len(lf)),
            "right_today": int(today["correct"].sum()) if len(today) else 0}


def to_cloud() -> list[str]:
    """Copy this computer's live-test state into cloud/ so GitHub (and every device using the online copy)
    has the same forecasts, journals, learning and reviews. Same layout the GitHub daily run uses."""
    import shutil
    c = Path("cloud"); (c / "journals").mkdir(parents=True, exist_ok=True); (c / "live").mkdir(exist_ok=True)
    done = []
    for f in Path("ledger_lab").glob("*_journal.sqlite"):
        shutil.copy2(f, c / "journals" / f.name); done.append(f.name)
    for src, dst in (("state/latest.json", "latest.json"), ("state/learning.json", "learning.json"),
                     ("state/learning_log.json", "learning_log.json"), ("state/latest_after_close.json", "latest_after_close.json")):
        if Path(src).exists():
            shutil.copy2(src, c / dst); done.append(dst)
    for f in LIVE.glob("*"):
        shutil.copy2(f, c / "live" / f.name); done.append("live/" + f.name)
    return done
