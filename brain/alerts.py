"""Prediction alerts (no trading): a strong call appears, a call flips, big news, or a price crosses a level.

Rules live in state/settings.json -> "alerts". Each alert fires at most once per day per rule, and is sent
over the same free channels as the morning message (WhatsApp/email/Telegram/ntfy) and shown in the app.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
STATE = Path("state/alerts_state.json")
LOG = Path("state/alerts_log.json")
DEFAULT = {"strong_call": True, "call_flip": True, "big_news": True, "price": []}


def _load(p, default):
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


def _fire(key: str, text: str, fired: list, state: dict, today: str):
    if state.get(key) == today:
        return
    state[key] = today
    fired.append({"key": key, "text": text, "at": datetime.now(IST).isoformat(timespec="minutes")})


def check_forecasts(details: list[dict], previous: dict, rules: dict) -> list[dict]:
    """After a daily run: compare today's calls with the previous ones."""
    rules = {**DEFAULT, **(rules or {})}
    state = _load(STATE, {}); today = datetime.now(IST).date().isoformat(); fired: list = []
    for d in details:
        k = f"{d['key']}|{d['threshold']}|{d['timing']}"
        ex = d.get("extras") or {}
        if rules["strong_call"] and ex.get("strong"):
            st = ex["strong"]
            _fire(f"strong|{k}|{d['asof']}", f"⭐ Strong call: {d['name']} {st['direction']} next session "
                  f"(right {st['check_accuracy']:.0%} on such days since 2023)", fired, state, today)
        old = previous.get(k)
        if rules["call_flip"] and old and old.get("mood") in ("bullish", "bearish") and d["mood"] in ("bullish", "bearish") \
                and old["mood"] != d["mood"] and old.get("asof") != d["asof"]:
            _fire(f"flip|{k}|{d['asof']}", f"🔄 {d['name']} flipped from {old['mood'].upper()} to {d['mood'].upper()} "
                  f"(up {d['p_up']:.0%} / down {d['p_down']:.0%})", fired, state, today)
        nc = d.get("news") or {}
        if rules["big_news"] and nc.get("big_event"):
            names = ", ".join(e["name"].lower() for e in nc.get("events", []) if e.get("big_move_risk"))
            _fire(f"news|{k}|{d['asof']}", f"📰 Big news for {d['name']}: {names}. Moves may be bigger than usual.", fired, state, today)
    STATE.parent.mkdir(exist_ok=True); STATE.write_text(json.dumps(state))
    _log(fired)
    return fired


def check_prices(quotes: dict, rules: dict, resolve_key) -> list[dict]:
    """While prices are live: price-level alerts. quotes = {key: {ltp, name}}."""
    rules = {**DEFAULT, **(rules or {})}
    state = _load(STATE, {}); today = datetime.now(IST).date().isoformat(); fired: list = []
    for i, r in enumerate(rules.get("price") or []):
        key = resolve_key(r.get("symbol", ""), r.get("exchange", "NSE"))
        q = quotes.get(key)
        if not q or q.get("ltp") is None:
            continue
        lvl = float(r.get("level") or 0); side = r.get("when", "above")
        hit = q["ltp"] >= lvl if side == "above" else q["ltp"] <= lvl
        if hit and lvl:
            _fire(f"price|{i}|{key}|{side}|{lvl}", f"🔔 {q.get('name', key)} is {side} {lvl:,.2f} (now {q['ltp']:,.2f})",
                  fired, state, today)
    STATE.parent.mkdir(exist_ok=True); STATE.write_text(json.dumps(state))
    _log(fired)
    return fired


def _log(fired):
    if not fired:
        return
    log = _load(LOG, [])
    log = (fired + log)[:200]
    LOG.write_text(json.dumps(log))


def recent(n=50) -> list[dict]:
    return _load(LOG, [])[:n]
