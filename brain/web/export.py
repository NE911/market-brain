"""Export a read-only copy of the app (for free hosting on GitHub Pages)."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from .server import STATIC, backtest_list, review_rows, watch_quotes
from . import market as MK


def export_static(out="site") -> Path:
    o = Path(out)
    if o.exists():
        shutil.rmtree(o)
    (o / "data").mkdir(parents=True)
    for f in STATIC.iterdir():
        shutil.copy(f, o / f.name)
    lp = Path("state/latest.json")
    latest = list(json.loads(lp.read_text()).values()) if lp.exists() else []
    (o / "data/latest.json").write_text(json.dumps(latest, default=str))
    (o / "data/review.json").write_text(json.dumps(review_rows(), default=str))
    tests = backtest_list()
    (o / "data/backtests.json").write_text(json.dumps(tests, default=str))
    (o / "data/status.json").write_text(json.dumps({"version": "1.0", "static": True, "exported": time.strftime("%Y-%m-%d %H:%M")}))
    # market information (prices as of the last close)
    (o / "data/strip.json").write_text(json.dumps(MK.strip(False), default=str))
    (o / "data/watch.json").write_text(json.dumps(watch_quotes(False), default=str))
    for d in {x["key"]: x for x in latest}.values():
        q = MK.instrument_info(d.get("query") or d["name"], d["exchange"])
        if q:
            (o / f"data/quote_{d['key']}.json").write_text(json.dumps(q, default=str))
        for rng in ("1M", "6M", "1Y", "5Y"):
            c = MK.candles(d.get("query") or d["name"], d["exchange"], rng)
            if c:
                (o / f"data/candles_{d['key']}_{rng}.json").write_text(json.dumps(c, default=str))
    wp = Path("state/weekly/latest.json")
    (o / "data/weekly.json").write_text(wp.read_text() if wp.exists() else "{}")
    from . import scorecard as SC
    try:
        (o / "data/scorecard.json").write_text(json.dumps(SC.build(latest, review_rows()), default=str))
    except Exception as e:
        print("scorecard skipped:", e)
    from . import history as HI
    try:
        (o / "data/history_index.json").write_text(json.dumps({"items": HI.index(latest), "reasons": HI.reasons_json(), "goal": HI.GOAL}))
        for d in latest:
            h = HI.build(d)
            if h:
                (o / f"data/history_{d['key']}.json").write_text(json.dumps(h, separators=(",", ":"), default=str))
    except Exception as e:
        print("history skipped:", e)
    from . import boards as BD
    try:
        (o / "data/board.json").write_text(json.dumps({**BD.board(latest), "against": BD.against_list(latest)}, default=str))
    except Exception as e:
        print("board skipped:", e)
    for d in latest:
        try:
            v = BD.vs_market(d, latest)
            if v:
                (o / f"data/vsmarket_{d['key']}.json").write_text(json.dumps(v, default=str))
        except Exception:
            pass
    from .. import premarket as PRE
    for k in {x["key"] for x in latest}:
        try:
            (o / f"data/premarket_{k}.json").write_text(json.dumps(PRE.build(k), default=str))
        except Exception:
            pass
    from ..lab import strategy as ST
    (o / "data/strategy_index.json").write_text(json.dumps(ST.index()))
    for sp in Path("reports_lab").glob("strategy_*.json"):
        shutil.copy(sp, o / "data" / sp.name)
    for name in ("learning", "learning_log"):
        lp = Path(f"state/{name}.json")
        (o / f"data/{name}.json").write_text(lp.read_text() if lp.exists() else ("{}" if name == "learning" else "[]"))
    (o / "reports").mkdir()
    for t in tests:
        src = Path("reports_lab") / Path(t["report"]).name
        if src.exists():
            shutil.copy(src, o / "reports" / src.name)
    from .. import ota as OTA                     # lets open pages notice a new version and offer a reload
    (o / "version.json").write_text(json.dumps({"version": OTA.current_version(), "built": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())}))
    (o / ".nojekyll").write_text("")
    return o
