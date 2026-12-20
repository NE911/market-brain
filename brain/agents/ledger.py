"""Ledger Agent: append-only, hash-chained record of every run, prediction and outcome.

Predictions are never updated. Outcomes are written to a separate table when
the horizon expires. `verify()` recomputes the chain so silent edits are caught.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(run_id TEXT PRIMARY KEY, created REAL, label TEXT, config TEXT,
    data_notes TEXT, includes_holdout INTEGER, status TEXT);
CREATE TABLE IF NOT EXISTS predictions(id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, asof TEXT,
    horizon INTEGER, payload TEXT, prev_hash TEXT, hash TEXT);
CREATE TABLE IF NOT EXISTS outcomes(id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, asof TEXT,
    horizon INTEGER, payload TEXT, prev_hash TEXT, hash TEXT);
CREATE TABLE IF NOT EXISTS summaries(run_id TEXT PRIMARY KEY, payload TEXT);
CREATE INDEX IF NOT EXISTS ix_pred ON predictions(run_id, asof, horizon);
CREATE INDEX IF NOT EXISTS ix_out ON outcomes(run_id, asof, horizon);
"""


def _h(prev: str, payload: str) -> str:
    return hashlib.sha256((prev + payload).encode()).hexdigest()


class LedgerAgent:
    name = "LedgerAgent"
    role = "Permanently record every prediction before its outcome is known"

    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)
        self._last = {"predictions": None, "outcomes": None}
        self._buf = {"predictions": [], "outcomes": []}

    def start_run(self, label: str, config: dict, notes: list[str], includes_holdout: bool) -> str:
        run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + hashlib.sha1(json.dumps(config, sort_keys=True).encode()).hexdigest()[:6]
        self.db.execute("INSERT INTO runs VALUES(?,?,?,?,?,?,?)",
                        (run_id, time.time(), label, json.dumps(config), json.dumps(notes), int(includes_holdout), "running"))
        self.db.commit()
        return run_id

    def _tail(self, table):
        if self._last[table] is None:
            row = self.db.execute(f"SELECT hash FROM {table} ORDER BY id DESC LIMIT 1").fetchone()
            self._last[table] = row[0] if row else "GENESIS"
        return self._last[table]

    def _append(self, table, run_id, asof, horizon, payload: dict):
        s = json.dumps(payload, sort_keys=True, default=float)
        prev = self._tail(table)
        h = _h(prev, f"{run_id}|{asof}|{horizon}|{s}")
        self._buf[table].append((run_id, asof, horizon, s, prev, h))
        self._last[table] = h
        if len(self._buf[table]) >= 500:
            self.flush()

    def record_prediction(self, run_id, asof, horizon, payload):
        self._append("predictions", run_id, asof, horizon, payload)

    def record_outcome(self, run_id, asof, horizon, payload):
        self._append("outcomes", run_id, asof, horizon, payload)

    def flush(self):
        for t, rows in self._buf.items():
            if rows:
                self.db.executemany(f"INSERT INTO {t}(run_id,asof,horizon,payload,prev_hash,hash) VALUES(?,?,?,?,?,?)", rows)
                self._buf[t] = []
        self.db.commit()

    def finish_run(self, run_id, summary: dict):
        self.flush()
        self.db.execute("INSERT OR REPLACE INTO summaries VALUES(?,?)", (run_id, json.dumps(summary, default=float)))
        self.db.execute("UPDATE runs SET status='done' WHERE run_id=?", (run_id,))
        self.db.commit()

    # -- queries ---------------------------------------------------------------
    def verify(self) -> dict:
        res = {}
        for t in ("predictions", "outcomes"):
            prev, n, bad = "GENESIS", 0, None
            for run_id, asof, hz, payload, p, h in self.db.execute(
                    f"SELECT run_id,asof,horizon,payload,prev_hash,hash FROM {t} ORDER BY id"):
                n += 1
                if p != prev or _h(prev, f"{run_id}|{asof}|{hz}|{payload}") != h:
                    bad = (run_id, asof, hz)
                    break
                prev = h
            res[t] = {"rows_checked": n, "ok": bad is None, "first_bad": bad}
        return res

    def runs(self):
        return self.db.execute("SELECT run_id,label,created,includes_holdout,status FROM runs ORDER BY created").fetchall()

    def latest_run(self):
        r = self.db.execute("SELECT run_id FROM runs WHERE status='done' ORDER BY created DESC LIMIT 1").fetchone()
        return r[0] if r else None

    def n_trials(self) -> int:
        # distinct configurations = distinct research trials (repeat daily cycles are not new trials)
        return self.db.execute("SELECT COUNT(DISTINCT config) FROM runs WHERE status='done'").fetchone()[0]

    def holdout_touches(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM runs WHERE includes_holdout=1").fetchone()[0]

    def prediction(self, run_id, asof, horizon):
        r = self.db.execute("SELECT payload FROM predictions WHERE run_id=? AND asof=? AND horizon=?",
                            (run_id, asof, horizon)).fetchone()
        return json.loads(r[0]) if r else None

    def outcome(self, run_id, asof, horizon):
        r = self.db.execute("SELECT payload FROM outcomes WHERE run_id=? AND asof=? AND horizon=?",
                            (run_id, asof, horizon)).fetchone()
        return json.loads(r[0]) if r else None

    def summary(self, run_id):
        r = self.db.execute("SELECT payload FROM summaries WHERE run_id=?", (run_id,)).fetchone()
        return json.loads(r[0]) if r else None

    def nearest_date(self, run_id, asof, horizon):
        r = self.db.execute("SELECT asof FROM predictions WHERE run_id=? AND horizon=? AND asof<=? ORDER BY asof DESC LIMIT 1",
                            (run_id, horizon, asof)).fetchone()
        return r[0] if r else None
