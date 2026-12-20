"""Forward Journal: the record of REAL future forecasts.

A backtest can be argued with; a forecast written down before the market
opened cannot. Each forecast is appended once (first write wins), hash-chained,
and scored automatically when enough new data has arrived.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS forward_forecasts(id INTEGER PRIMARY KEY AUTOINCREMENT, written_at REAL,
    asof TEXT, horizon INTEGER, run_id TEXT, validated INTEGER, payload TEXT, prev_hash TEXT, hash TEXT,
    UNIQUE(asof, horizon));
CREATE TABLE IF NOT EXISTS forward_outcomes(id INTEGER PRIMARY KEY AUTOINCREMENT, scored_at REAL,
    asof TEXT, horizon INTEGER, payload TEXT, prev_hash TEXT, hash TEXT, UNIQUE(asof, horizon));
"""
NAMES = {0: "DOWN", 1: "SIDEWAYS", 2: "UP"}


def _h(prev, s):
    return hashlib.sha256((prev + s).encode()).hexdigest()


class ForwardJournal:
    name = "ForwardJournal"
    role = "Record real forecasts before the outcome exists and score them afterwards"

    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)

    def _tail(self, table):
        r = self.db.execute(f"SELECT hash FROM {table} ORDER BY id DESC LIMIT 1").fetchone()
        return r[0] if r else "GENESIS"

    def record(self, asof: str, horizon: int, run_id: str, validated: bool, payload: dict) -> bool:
        """Returns False if a forecast for (asof, horizon) already exists (never overwritten)."""
        if self.db.execute("SELECT 1 FROM forward_forecasts WHERE asof=? AND horizon=?", (asof, horizon)).fetchone():
            return False
        s = json.dumps(payload, sort_keys=True, default=float)
        prev = self._tail("forward_forecasts")
        h = _h(prev, f"{asof}|{horizon}|{run_id}|{int(validated)}|{s}")
        self.db.execute("INSERT INTO forward_forecasts(written_at,asof,horizon,run_id,validated,payload,prev_hash,hash) "
                        "VALUES(?,?,?,?,?,?,?,?)", (time.time(), asof, horizon, run_id, int(validated), s, prev, h))
        self.db.commit()
        return True

    def score(self, close: pd.Series, labels: dict) -> list[dict]:
        """Score every unscored forecast whose horizon has passed in the data we now have."""
        done = []
        pending = self.db.execute(
            "SELECT f.asof, f.horizon, f.payload FROM forward_forecasts f LEFT JOIN forward_outcomes o "
            "ON f.asof=o.asof AND f.horizon=o.horizon WHERE o.id IS NULL ORDER BY f.asof").fetchall()
        idx = close.index
        for asof, hz, payload in pending:
            p = json.loads(payload)
            pos = idx.searchsorted(pd.Timestamp(asof))
            if pos >= len(idx) or idx[pos] != pd.Timestamp(asof) or hz not in labels or pos + hz >= len(idx):
                continue
            lab = labels[hz].iloc[pos]
            y, ret = int(lab["cls"]), float(lab["ret"])
            probs = np.array([p["p_down"], p["p_side"], p["p_up"]])
            out = {"class": y, "outcome": NAMES[y], "return": round(ret, 6),
                   "realised_on": idx[pos + hz].date().isoformat(),
                   "log_loss": round(float(-np.log(max(probs[y], 1e-6))), 4),
                   "in_range": bool(p["range"][0] <= ret <= p["range"][1]),
                   "signal": p["signal"],
                   "signal_correct": None if p["signal"] in ("UNCERTAIN", "SIDEWAYS")
                   else bool((p["signal"] == "BULLISH" and ret > 0) or (p["signal"] == "BEARISH" and ret < 0)),
                   "clim_log_loss": round(float(-np.log(max(p.get("base_rate", [1 / 3] * 3)[y], 1e-6))), 4)}
            s = json.dumps(out, sort_keys=True)
            prev = self._tail("forward_outcomes")
            self.db.execute("INSERT INTO forward_outcomes(scored_at,asof,horizon,payload,prev_hash,hash) VALUES(?,?,?,?,?,?)",
                            (time.time(), asof, hz, s, prev, _h(prev, f"{asof}|{hz}|{s}")))
            done.append({"asof": asof, "horizon": hz, **out})
        self.db.commit()
        return done

    def track_record(self, last: int = 10) -> dict:
        rows = self.db.execute(
            "SELECT f.asof, f.horizon, f.validated, f.payload, o.payload FROM forward_forecasts f "
            "LEFT JOIN forward_outcomes o ON f.asof=o.asof AND f.horizon=o.horizon ORDER BY f.asof").fetchall()
        per_h, recent = {}, []
        for asof, hz, val, fp, op in rows:
            f = json.loads(fp); o = json.loads(op) if op else None
            d = per_h.setdefault(hz, {"forecasts": 0, "scored": 0, "ll": [], "clim": [], "sig": [], "inrange": []})
            d["forecasts"] += 1
            if o:
                d["scored"] += 1; d["ll"].append(o["log_loss"]); d["clim"].append(o["clim_log_loss"])
                d["inrange"].append(o["in_range"])
                if o["signal_correct"] is not None:
                    d["sig"].append(o["signal_correct"])
            recent.append({"asof": asof, "horizon": hz, "validated_model": bool(val), "signal": f["signal"],
                           "p_up": f["p_up"], "p_down": f["p_down"],
                           "outcome": (f"{o['outcome']} {o['return']:+.2%}" if o else "pending")})
        summary = {}
        for hz, d in per_h.items():
            summary[hz] = {"forecasts": d["forecasts"], "scored": d["scored"],
                           "mean_log_loss": float(np.mean(d["ll"])) if d["ll"] else None,
                           "base_rate_log_loss": float(np.mean(d["clim"])) if d["clim"] else None,
                           "signals_taken": len(d["sig"]),
                           "signal_hit_rate": float(np.mean(d["sig"])) if d["sig"] else None,
                           "range_coverage": float(np.mean(d["inrange"])) if d["inrange"] else None}
        note = ("Fewer than ~60 scored forecasts per horizon is too few to judge skill; treat as anecdotal."
                if not summary or min(v["scored"] for v in summary.values()) < 60 else "")
        return {"by_horizon": summary, "recent": recent[-last:], "note": note}

    def verify(self) -> dict:
        res = {}
        for t, fmt in (("forward_forecasts", "{asof}|{horizon}|{run_id}|{validated}|{payload}"),
                       ("forward_outcomes", "{asof}|{horizon}|{payload}")):
            cols = "asof,horizon,run_id,validated,payload,prev_hash,hash" if "run_id" in fmt else "asof,horizon,payload,prev_hash,hash"
            prev, ok, n = "GENESIS", True, 0
            for row in self.db.execute(f"SELECT {cols} FROM {t} ORDER BY id"):
                n += 1
                d = dict(zip(cols.split(","), row))
                if d["prev_hash"] != prev or _h(prev, fmt.format(**d)) != d["hash"]:
                    ok = False; break
                prev = d["hash"]
            res[t] = {"rows": n, "ok": ok}
        return res
