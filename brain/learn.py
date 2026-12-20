"""Self-learning: the tool keeps checking its own record and adjusts how much to trust each call.

What it learns (all from its own scored forecasts; nothing from the future)
- Recent form: right % over the last 60 and 250 scored days versus its 10-year average.
- Where it works and where it doesn't: right % by market condition (regime), by India VIX level,
  by geopolitical-risk level (Caldara-Iacoviello daily GPR index) and by how confident the call was.
- Which paper-trade rule has been working lately (from the 10-year strategy test, past data only).
It turns these into plain-words lessons and a trust note for today's call ("normal" or "caution").

What it does NOT do
- It never rewrites the model's percentages by hand. The models themselves already retrain on the newest
  data on a schedule and whenever drift is detected (see brain.py). This layer only decides how much to
  trust today's call, and every lesson is logged with its date so the learning itself can be checked later.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

LOOK = 500          # sessions of memory for "lately"
MIN_N = 60          # never judge a condition on fewer days
WEAK, STRONG = 0.52, 0.62
STATE = Path("state/learning.json")
LOG = Path("state/learning_log.json")


def _bucket_vix(v: float) -> str:
    return "calm (VIX < 13)" if v < 13 else "normal (13-16)" if v < 16 else "nervous (16-20)" if v < 20 else "fearful (20+)"


def _bucket_gpr(pctile: float) -> str:
    return "low" if pctile < 0.5 else "normal" if pctile < 0.75 else "high" if pctile < 0.9 else "very high"


def _side(df: pd.DataFrame, key: str, name: str, col: str) -> pd.Series | None:
    p = Path("data_lab") / key / f"{name}.csv"
    if not p.exists():
        return None
    s = pd.read_csv(p, parse_dates=["date"]).set_index("date")[col].astype(float).sort_index()
    return s


def records(stem: str, key: str, out_dir="reports_lab") -> pd.DataFrame:
    """10-year out-of-sample record plus the live journal, one row per scored forecast."""
    pp = Path(out_dir) / f"{stem}_predictions.csv"
    d = pd.read_csv(pp, parse_dates=["date"])
    d = d[d["actual_up"].notna()].copy()
    d["right"] = d["actual_up"].astype(bool) == d["call_up"].astype(bool)
    d["conf"] = np.maximum(d["p_up"], d["p_down"])
    d["source"] = "10-year test"
    d = d[["date", "right", "conf", "regime", "signal", "source"]]
    # live journal rows (forecasts written before the outcome existed)
    try:
        import sqlite3
        jp = Path("ledger_lab") / f"{stem[len('lab_'):]}_journal.sqlite"
        if jp.exists():
            db = sqlite3.connect(jp)
            live = []
            for asof, fp, op in db.execute("SELECT f.asof, f.payload, o.payload FROM forward_forecasts f JOIN forward_outcomes o "
                                           "ON f.asof=o.asof AND f.horizon=o.horizon"):
                fj, oj = json.loads(fp), json.loads(op)
                up = fj["p_up"] >= fj["p_down"]
                live.append({"date": pd.Timestamp(asof), "right": (oj["return"] > 0) == up, "conf": max(fj["p_up"], fj["p_down"]),
                             "regime": fj.get("regime"), "signal": fj.get("signal"), "source": "live"})
            db.close()
            if live:
                L = pd.DataFrame(live)
                d = pd.concat([d, L[L["date"] > d["date"].max()]], ignore_index=True)
    except Exception:
        pass
    vix = _side(d, key, "india_vix", "close")
    if vix is not None:
        d["vix"] = vix.reindex(d["date"], method="ffill").to_numpy()
    gpr = _side(d, key, "gpr_daily", "gprd")
    if gpr is not None:
        pct = gpr.rolling(756, min_periods=250).apply(lambda w: (w[:-1] < w[-1]).mean(), raw=True)
        d["gpr_pct"] = pct.reindex(d["date"], method="ffill").to_numpy()
    return d.sort_values("date").reset_index(drop=True)


def _table(d: pd.DataFrame, col: str, f=None) -> list[dict]:
    if col not in d or d[col].isna().all():
        return []
    g = d.dropna(subset=[col]).copy()
    g["_b"] = g[col].map(f) if f else g[col]
    rows = []
    recent = g[g["date"] > g["date"].max() - pd.Timedelta(days=int(LOOK * 1.45))]
    for b, s in g.groupby("_b"):
        r = recent[recent["_b"] == b]
        rows.append({"bucket": str(b), "days": int(len(s)), "right": float(s["right"].mean()),
                     "recent_days": int(len(r)), "recent_right": float(r["right"].mean()) if len(r) else None})
    return sorted(rows, key=lambda x: -x["days"])


def profile(stem: str, key: str, out_dir="reports_lab") -> dict:
    d = records(stem, key, out_dir)
    calls = d[d["signal"].isin(["BULLISH", "BEARISH"])] if "signal" in d else d
    base = calls if len(calls) >= MIN_N else d
    out = {"stem": stem, "key": key, "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "scored": int(len(base)), "live_scored": int((base["source"] == "live").sum()),
           "overall": float(base["right"].mean()),
           "last60": float(base["right"].tail(60).mean()), "last250": float(base["right"].tail(250).mean()),
           "by_regime": _table(base, "regime"), "by_vix": _table(base, "vix", _bucket_vix),
           "by_geo": _table(base, "gpr_pct", _bucket_gpr),
           "by_confidence": _table(base, "conf", lambda c: "55%+" if c >= 0.55 else "50-55%")}
    out["lessons"] = lessons(out)
    sp = Path(out_dir) / f"strategy_{stem}.json"
    if sp.exists():
        s = json.loads(sp.read_text())
        log = s.get("self_pick_log") or []
        cur = log[-1][1] if log else None
        out["strategy_now"] = {"rule": cur, "name": (s["rules"].get(cur) or {}).get("name") if cur else "Stand aside",
                               "why": "picked from the last 500 sessions' net result after charges, past data only",
                               "verdict": s.get("verdict")}
    return out


def _verdict(row: dict, overall: float) -> str | None:
    """A condition counts only with enough days AND a gap bigger than chance (about 2 standard errors)."""
    n = row["days"]
    if n < MIN_N:
        return None
    se = (overall * (1 - overall) / n) ** 0.5
    gap = row["right"] - overall
    if row["right"] < WEAK or gap < -max(0.05, 2 * se):
        return "weak"
    if gap > max(0.05, 2 * se):
        return "strong"
    return None


def lessons(p: dict) -> list[str]:
    L = []
    o, r60 = p["overall"], p["last60"]
    if r60 < o - 0.06:
        L.append(f"Form is fading: right {r60:.0%} over the last 60 calls vs {o:.0%} on average. Trust today's call less.")
    elif r60 > o + 0.06:
        L.append(f"In good form: right {r60:.0%} over the last 60 calls vs {o:.0%} on average.")
    for name, rows in (("market condition", p["by_regime"]), ("India VIX", p["by_vix"]), ("geopolitical risk", p["by_geo"])):
        for row in rows:
            v = _verdict(row, o)
            if v == "weak":
                L.append(f"Weaker when {name} is '{row['bucket']}': right {row['right']:.0%} over {row['days']} days (average {o:.0%}).")
            elif v == "strong":
                L.append(f"Stronger when {name} is '{row['bucket']}': right {row['right']:.0%} over {row['days']} days (average {o:.0%}).")
    if not L:
        L.append("No condition stands out: accuracy is about the same across market moods, VIX and geopolitical risk.")
    return L


def today_note(p: dict | None, regime: str | None, vix: float | None, gpr_pct: float | None) -> dict | None:
    """Trust note for today's call from what the tool has learnt."""
    if not p:
        return None
    flags, goods = [], []
    look = [("market condition", p["by_regime"], regime),
            ("India VIX", p["by_vix"], _bucket_vix(vix) if vix is not None else None),
            ("geopolitical risk", p["by_geo"], _bucket_gpr(gpr_pct) if gpr_pct is not None else None)]
    for name, rows, b in look:
        row = next((r for r in rows if r["bucket"] == b), None)
        if not row:
            continue
        v = _verdict(row, p["overall"])
        if v == "weak":
            flags.append(f"{name} is '{b}', where it has been right only {row['right']:.0%} ({row['days']} days)")
        elif v == "strong":
            goods.append(f"{name} is '{b}', where it has been right {row['right']:.0%} ({row['days']} days)")
    if p["last60"] < p["overall"] - 0.06:
        flags.append(f"recent form is weak ({p['last60']:.0%} over the last 60 calls)")
    return {"trust": "caution" if flags else ("good" if goods else "normal"), "flags": flags, "goods": goods,
            "regime": regime, "vix": vix, "gpr_pct": gpr_pct}


def update_all(out_dir="reports_lab", stems: dict | None = None) -> dict:
    """Refresh every profile; log lessons that are new since last time."""
    prev = json.loads(STATE.read_text()) if STATE.exists() else {}
    log = json.loads(LOG.read_text()) if LOG.exists() else []
    new = {}
    for pp in sorted(Path(out_dir).glob("lab_*_predictions.csv")):
        stem = pp.name[:-len("_predictions.csv")]
        timing = "after_close" if stem.endswith("after_close") else "pre_open"
        key = stem[len("lab_"):-len("_" + timing)].rsplit("_", 1)[0]
        if not (Path("data_lab") / key / "instrument.csv").exists():
            continue
        try:
            p = profile(stem, key, out_dir)
        except Exception as e:                       # one bad file never stops the rest
            p = {"stem": stem, "key": key, "error": str(e)}
        new[stem] = p
        old = set((prev.get(stem) or {}).get("lessons") or [])
        for l in p.get("lessons") or []:
            if l not in old:
                log.append({"when": p.get("updated"), "stem": stem, "lesson": l})
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(new, indent=1, default=str))
    LOG.write_text(json.dumps(log[-300:], indent=1))
    return new


def load(stem: str) -> dict | None:
    if not STATE.exists():
        return None
    return json.loads(STATE.read_text()).get(stem)


def test_filter(stem: str, key: str, out_dir="reports_lab") -> dict:
    """Honest check of the learning itself: if, on each day, we had skipped calls in conditions the tool had
    learnt (from earlier days only) to be weak, would the kept calls have been more accurate?"""
    d = records(stem, key, out_dir)
    d = d[d["signal"].isin(["BULLISH", "BEARISH"])].reset_index(drop=True)
    if "vix" in d:
        d["vb"] = d["vix"].map(lambda v: _bucket_vix(v) if pd.notna(v) else None)
    if "gpr_pct" in d:
        d["gb"] = d["gpr_pct"].map(lambda v: _bucket_gpr(v) if pd.notna(v) else None)
    keep = np.ones(len(d), bool)
    res = d["right"].to_numpy()
    for i in range(len(d)):
        lo = max(0, i - LOOK)
        for col in ("regime", "vb", "gb"):
            if col not in d:
                continue
            v = d.at[i, col]
            past = d[col].to_numpy()[lo:max(lo, i - 1)]
            m = past == v
            if m.sum() >= MIN_N and res[lo:max(lo, i - 1)][m].mean() < WEAK:
                keep[i] = False
    dev = (d["date"] <= "2022-12-31").to_numpy()
    out = {}
    for nm, msk in (("2017-2022", dev), ("2023 on", ~dev)):
        a, k = d[msk], d[msk & keep]
        out[nm] = {"all_calls": int(len(a)), "all_right": float(a["right"].mean()) if len(a) else None,
                   "kept_calls": int(len(k)), "kept_right": float(k["right"].mean()) if len(k) else None}
    return out
