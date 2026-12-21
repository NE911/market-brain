"""Market Brain web app server - Python standard library only (runs on a PC and inside the Android app).

  python -m brain web                 # http://127.0.0.1:8790  (this PC only)
  python -m brain web --lan           # also reachable from your phone on the same Wi-Fi
Environment: MB_DATA_DIR (working folder for data/ledgers/reports), MB_HOST, MB_PORT, MB_ANDROID=1.
"""
from __future__ import annotations

import ipaddress
import json
from datetime import datetime, timedelta
import mimetypes
import os
import queue
import socket
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

STATIC = Path(__file__).resolve().parent / "static"
DEFAULT_SETTINGS = {
    "watchlist": [
        {"symbol": "nifty 50", "exchange": "NSE", "points": 5},
        {"symbol": "sensex", "exchange": "BSE", "points": 5},
        {"symbol": "bank nifty", "exchange": "NSE", "points": 10},
        # sector indices: % moves (their levels differ a lot)
        {"symbol": "nifty it", "exchange": "NSE", "pct": 0.5},
        {"symbol": "nifty pharma", "exchange": "NSE", "pct": 0.5},
        {"symbol": "nifty auto", "exchange": "NSE", "pct": 0.5},
        {"symbol": "nifty fmcg", "exchange": "NSE", "pct": 0.5},
        {"symbol": "nifty metal", "exchange": "NSE", "pct": 0.5},
        {"symbol": "nifty psu bank", "exchange": "NSE", "pct": 0.5},
        # Nifty 50 heavyweights (% works better than points for shares)
        {"symbol": "reliance", "exchange": "NSE", "points": 2},
        {"symbol": "hdfc bank", "exchange": "NSE", "pct": 1},
        {"symbol": "icici bank", "exchange": "NSE", "pct": 1},
        {"symbol": "infosys", "exchange": "NSE", "pct": 1},
        {"symbol": "tcs", "exchange": "NSE", "pct": 1},
        {"symbol": "bharti airtel", "exchange": "NSE", "pct": 1},
        {"symbol": "sbi", "exchange": "NSE", "pct": 1},
        {"symbol": "l&t", "exchange": "NSE", "pct": 1},
        {"symbol": "itc", "exchange": "NSE", "pct": 1},
        {"symbol": "hindustan unilever", "exchange": "NSE", "pct": 1},
        {"symbol": "tata motors", "exchange": "NSE", "pct": 1},
    ],
    "timing": "pre_open",
    "auto_fetch": True,
    "news_check": True,
    "alerts": {"strong_call": True, "call_flip": True, "big_news": True, "price": []},
    "live_prices": True,
    "cloud_sync": True,         # pull the shared forecasts/journals/learning from GitHub (read-only)
    "update_repo": "",          # owner/repo on GitHub that publishes over-the-air updates
    "auto_update": True,        # check for updates when the app starts
    "feeds": {"order": ["angel", "yahoo"], "angel": {"api_key": "", "client_code": "", "mpin": "", "totp_secret": ""}},
    "notify_after_daily": True,
    "notify": {},
}
SECRET_KEYS = {"whatsapp_apikey", "email_password", "telegram_token"}
ANGEL_SECRETS = {"api_key", "mpin", "totp_secret"}


# ----------------------------------------------------------------------------- settings
def settings_path() -> Path:
    return Path("state") / "settings.json"


def load_settings() -> dict:
    p = settings_path()
    s = json.loads(json.dumps(DEFAULT_SETTINGS))
    if p.exists():
        try:
            s.update(json.loads(p.read_text()))
        except Exception:
            pass
    return s


def save_settings(new: dict) -> dict:
    cur = load_settings()
    if "notify" in new:   # keep stored secrets when the form sends the masked placeholder
        n = dict(cur.get("notify", {}))
        for k, v in (new.get("notify") or {}).items():
            if k in SECRET_KEYS and (v == "••••••" or v is None):
                continue
            n[k] = v
        new = {**new, "notify": n}
    if "feeds" in new:   # same for the Angel One login details
        old_a = (cur.get("feeds") or {}).get("angel") or {}
        na = dict(old_a)
        for k, v in ((new.get("feeds") or {}).get("angel") or {}).items():
            if k in ANGEL_SECRETS and (v == "••••••" or v is None):
                continue
            na[k] = (v or "").strip()
        new = {**new, "feeds": {**(cur.get("feeds") or {}), **(new.get("feeds") or {}), "angel": na}}
    cur.update({k: v for k, v in new.items() if k in DEFAULT_SETTINGS and k not in ("access_pin_hash", "access_salt")})
    settings_path().parent.mkdir(parents=True, exist_ok=True)
    settings_path().write_text(json.dumps(cur, indent=1))
    return cur


def public_settings() -> dict:
    s = load_settings()
    s["notify"] = {k: ("••••••" if (k in SECRET_KEYS and v) else v) for k, v in s.get("notify", {}).items()}
    f = dict(s.get("feeds") or {}); a = dict(f.get("angel") or {})
    f["angel"] = {k: ("••••••" if (k in ANGEL_SECRETS and v) else v) for k, v in a.items()}
    s["feeds"] = f
    s["access_pin_set"] = bool(s.pop("access_pin_hash", None)); s.pop("access_salt", None)
    return s


def watch_items(s: dict) -> list[str]:
    out = []
    for w in s["watchlist"]:
        tag = (f"{w['pct']}%" if w.get("pct") else f"{w.get('points', 5)}")
        out.append(f"{w['symbol']}@{w.get('exchange', 'NSE')}:{tag}")
    return out


# ----------------------------------------------------------------------------- jobs (one at a time: CPU heavy)
class Jobs:
    def __init__(self):
        self.q: queue.Queue = queue.Queue()
        self.jobs: dict[str, dict] = {}
        threading.Thread(target=self._worker, daemon=True, name="mb-jobs").start()

    def submit(self, kind: str, params: dict) -> str:
        jid = uuid.uuid4().hex[:10]
        self.jobs[jid] = {"id": jid, "kind": kind, "params": params, "status": "queued", "progress": "Waiting in line ...",
                          "created": time.time(), "result": None, "error": None}
        self.q.put(jid)
        return jid

    def _worker(self):
        while True:
            jid = self.q.get()
            j = self.jobs[jid]
            j["status"], j["started"] = "running", time.time()
            try:
                j["result"] = RUNNERS[j["kind"]](j["params"], lambda msg: j.__setitem__("progress", msg))
                j["status"] = "done"
            except Exception as e:
                j["status"], j["error"] = "error", f"{type(e).__name__}: {e}"
                j["trace"] = traceback.format_exc()[-2000:]
            j["finished"] = time.time()

    def running(self):
        return [j for j in self.jobs.values() if j["status"] in ("queued", "running")]


def _threshold(p: dict):
    if p.get("pct") not in (None, ""):
        return None, float(p["pct"]) / 100
    return float(p.get("points") or 5), None


def run_forecast(p: dict, progress) -> dict:
    from ..lab.daily import run_daily
    s = load_settings()
    pts, pct = _threshold(p)
    tag = f"{pct * 100:g}%" if pct else f"{pts:g}"
    item = f"{p['symbol']}@{p.get('exchange', 'NSE')}:{tag}"
    res = run_daily([item], p.get("exchange", "NSE"), None, None, p.get("timing") or s["timing"],
                    fetch_latest=bool(p.get("fetch", s["auto_fetch"])), verbose=False, progress=progress,
                    news=bool(s.get("news_check", True)))
    return {"details": res["details"]}


def run_daily_job(p: dict, progress) -> dict:
    from ..lab.daily import run_daily
    from ..notify import config_from_env
    s = load_settings()
    cfg = {**config_from_env(), **s.get("notify", {})} if (p.get("notify", s.get("notify_after_daily"))) else None
    lp = Path("state/latest.json")
    prev_latest = json.loads(lp.read_text()) if lp.exists() else {}
    res = run_daily(watch_items(s), "NSE", None, None, s["timing"], fetch_latest=bool(p.get("fetch", s["auto_fetch"])),
                    verbose=False, notify_cfg=cfg, progress=progress, news=bool(s.get("news_check", True)))
    nt = res.get("notified") or {}
    try:                                      # prediction alerts: strong call, flip, big news
        from ..alerts import check_forecasts
        from ..notify import send_message
        fired = check_forecasts(res["details"], prev_latest, s.get("alerts"))
        if fired:
            ncfg = {**config_from_env(), **s.get("notify", {})}
            send_message(ncfg, "Market Brain alert", "\n".join(f["text"] for f in fired))
        res["alerts"] = fired
    except Exception as e:
        res["alerts_error"] = str(e)
    Path("state").mkdir(exist_ok=True)
    Path("state/last_daily.json").write_text(json.dumps(res["details"], default=str))
    return {"details": res["details"], "alerts": res.get("alerts", []), "skipped": res.get("skipped", []), "notified": {k: v for k, v in nt.items() if not k.startswith("_")},
            "notification_text": nt.get("_body")}


def run_backtest_job(p: dict, progress) -> dict:
    from ..lab.backtest import run_backtest
    from ..lab.data import GLOBAL, fetch
    from ..lab.symbols import resolve
    inst = resolve(p["symbol"], p.get("exchange", "NSE"))
    if p.get("fetch", load_settings()["auto_fetch"]):
        progress(f"{inst.name}: downloading 10+ years of data ...")
        fetch([inst.ticker] + ([inst.benchmark] if inst.benchmark else []) + list(GLOBAL.values()), verbose=False)
    pts, pct = _threshold(p)
    progress(f"{inst.name}: testing every trading day of the last 10 years (a few minutes) ...")
    r = run_backtest(inst, pts, pct, p.get("timing") or load_settings()["timing"], placebo=bool(p.get("placebo", True)),
                     verbose=False)
    s = r["summary"]
    return {"name": inst.name, "exchange": inst.exchange, "kind": inst.kind,
            "report": "/reports/" + Path(r["report"]).name,
            "summary": {k: v for k, v in s.items() if k != "next_session_forecast"}}


def run_notify_test(p: dict, progress) -> dict:
    from ..notify import config_from_env, notify_all
    s = load_settings()
    lp = Path("state/last_daily.json")      # the morning list only, not one-off "Ask" forecasts
    details = json.loads(lp.read_text()) if lp.exists() else []
    if not details and Path("state/latest.json").exists():
        details = list(json.loads(Path("state/latest.json").read_text()).values())
    if not details:
        details = [{"name": "Nifty 50", "mood": "bullish", "p_up": 0.6, "p_down": 0.35, "threshold": "5 points",
                    "asof": time.strftime("%Y-%m-%d"), "validated": True}]
    res = notify_all({**config_from_env(), **s.get("notify", {})}, details[:6], "(test)")
    return {"notified": {k: v for k, v in res.items() if not k.startswith("_")}, "notification_text": res["_body"]}


def run_weekly(p: dict, progress) -> dict:
    from ..weekly import build, save, text
    from ..notify import config_from_env, send_message
    s = load_settings()
    lp = Path("state/latest.json")
    latest = list(json.loads(lp.read_text()).values()) if lp.exists() else []
    rep = build(review_rows(), latest, guess_rows())
    save(rep)
    title, body = text(rep)
    sent = send_message({**config_from_env(), **s.get("notify", {})}, title, body) if p.get("send", True) else {}
    return {"report": rep, "text": body, "sent": sent}


def run_update_job(p: dict, progress) -> dict:
    from .. import ota as OTA
    if os.environ.get("MB_ANDROID"):
        progress("Downloading and checking the update ...")
        r = OTA.stage(Path(os.environ.get("MB_DATA_DIR", ".")).parent / "ota", load_settings())
        return {**r, "message": ("Update downloaded and checked. Close and reopen the app to use it."
                                 if r.get("staged") else r.get("note") or r.get("error") or "Already up to date.")}
    if p.get("undo"):
        r = OTA.rollback_pc()
        return {**r, "message": "Previous version restored. Restart Market Brain to use it." if r.get("rolled_back") else r.get("note")}
    progress("Downloading and checking the update ...")
    r = OTA.apply_pc(load_settings())
    return {**r, "message": (f"Updated {r['from']} -> {r['to']}. Restart Market Brain (close the window and start it again)."
                             if r.get("applied") else r.get("error") or "Already up to date.")}


def run_strategy_job(p: dict, progress) -> dict:
    from ..lab import strategy as ST
    from .. import learn as LEARN
    progress("Replaying 10 years of calls as paper trades, after charges ...")
    rows = ST.run_all()
    progress("Updating what the tool has learnt about itself ...")
    LEARN.update_all()
    return {"tests": len(rows)}


RUNNERS = {"forecast": run_forecast, "daily": run_daily_job, "backtest": run_backtest_job, "notify_test": run_notify_test,
           "weekly": run_weekly, "strategy": run_strategy_job, "update": run_update_job}


# ----------------------------------------------------------------------------- your own guesses (paper-test journal)
GUESS_FILE = Path("state/my_guesses.json")


def _next_session(asof: str) -> datetime:
    d = datetime.fromisoformat(asof) + timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def save_guess(body: dict) -> dict:
    """Your guess for the next session; can be changed until 09:15 IST that day, then it is locked."""
    lp = Path("state/latest.json")
    latest = json.loads(lp.read_text()) if lp.exists() else {}
    k = body.get("id", "")
    d = latest.get(k)
    if not d:
        return {"error": "unknown forecast"}
    lock = _next_session(d["asof"]).replace(hour=9, minute=15)
    now_ist = datetime.utcnow() + timedelta(hours=5, minutes=30)
    if now_ist >= lock:
        return {"error": f"locked: guesses close at 09:15 IST on {lock.date().isoformat()}"}
    g = json.loads(GUESS_FILE.read_text()) if GUESS_FILE.exists() else {}
    gid = f"{k}|{d['asof']}"
    g[gid] = {"id": k, "key": d["key"], "name": d["name"], "threshold": d["threshold"], "timing": d["timing"], "asof": d["asof"],
              "guess": "up" if body.get("guess") == "up" else "down", "note": str(body.get("note", ""))[:200],
              "made_at": now_ist.isoformat(timespec="minutes"), "locks_at": lock.isoformat(timespec="minutes"),
              "tool": "up" if d["p_up"] >= d["p_down"] else "down", "tool_mood": d["mood"]}
    GUESS_FILE.parent.mkdir(exist_ok=True); GUESS_FILE.write_text(json.dumps(g, indent=1))
    return g[gid]


def guess_rows() -> list[dict]:
    g = json.loads(GUESS_FILE.read_text()) if GUESS_FILE.exists() else {}
    rev = {(r["key"], r["asof"]): r for r in review_rows() if r.get("key")}
    out = []
    for v in sorted(g.values(), key=lambda x: x["asof"], reverse=True):
        r = rev.get((v["key"], v["asof"]))
        ret = r.get("outcome_return") if r else None
        actual = None if ret is None else ("up" if ret > 0 else "down")
        out.append({**v, "actual": actual, "right": None if actual is None else v["guess"] == actual,
                    "tool_right": None if actual is None else v["tool"] == actual})
    return out


# ----------------------------------------------------------------------------- access from anywhere: PIN for remote visitors
import hashlib as _hl
import hmac as _hm
import secrets as _sec

_SESSION_KEY = _sec.token_hex(16)
_FAILS: dict = {}


def _pin_hash(pin: str) -> str:
    salt = (load_settings().get("access_salt") or "")
    return _hl.pbkdf2_hmac("sha256", pin.encode(), salt.encode(), 200_000).hex()


def set_pin(pin: str) -> dict:
    pin = (pin or "").strip()
    if pin and (len(pin) < 6 or not pin.isdigit()):
        return {"error": "use at least 6 digits"}
    s = load_settings()
    settings_path().parent.mkdir(parents=True, exist_ok=True)
    if not pin:
        s.pop("access_pin_hash", None)
    else:
        s["access_salt"] = _sec.token_hex(8)
        settings_path().write_text(json.dumps(s, indent=1))     # salt first, then hash with it
        s["access_pin_hash"] = _pin_hash(pin)
    settings_path().write_text(json.dumps(s, indent=1))
    return {"ok": True, "pin_set": bool(pin)}


def session_token() -> str:
    return _hm.new(_SESSION_KEY.encode(), (load_settings().get("access_pin_hash") or "").encode(), "sha256").hexdigest()


# ----------------------------------------------------------------------------- read-only data
def review_rows() -> list[dict]:
    import sqlite3

    from ..lab.explain import mood_of
    names = {}
    lp = Path("state/latest.json")
    if lp.exists():
        for d in json.loads(lp.read_text()).values():
            names[d["key"]] = (d["name"], d["exchange"], d["kind"])
    rows = []
    for f in sorted(Path("ledger_lab").glob("*_journal.sqlite")):
        db = sqlite3.connect(f)
        for asof, fp, op in db.execute("SELECT f.asof, f.payload, o.payload FROM forward_forecasts f LEFT JOIN "
                                       "forward_outcomes o ON f.asof=o.asof AND f.horizon=o.horizon"):
            fj = json.loads(fp); oj = json.loads(op) if op else None
            key = fj.get("key") or next((k for k in names if f.stem.startswith(k + "_")), f.stem.split("_")[0])
            name, ex, kind = names.get(key, (fj.get("symbol_name") or key, fj.get("exchange", ""), fj.get("kind", "")))
            lean = "UP" if fj["p_up"] >= fj["p_down"] else "DOWN"
            rows.append({"name": fj.get("symbol_name") or name, "exchange": fj.get("exchange") or ex, "kind": fj.get("kind") or kind,
                         "threshold": fj.get("threshold", ""), "asof": asof, "p_up": fj["p_up"], "p_down": fj["p_down"],
                         "lean": lean, "mood": mood_of(fj["p_up"], fj["p_down"], fj.get("signal", "")),
                         "strong": bool(fj.get("strong")), "news_mood": (fj.get("news") or {}).get("mood"),
                         "outcome_return": oj["return"] if oj else None, "realised_on": oj["realised_on"] if oj else None,
                         "close": fj.get("close"), "key": key,
                         "right": (None if not oj else ((oj["return"] > 0) == (lean == "UP")))})
        db.close()
    return sorted(rows, key=lambda r: r["asof"], reverse=True)


def backtest_list() -> list[dict]:
    import re

    from ..lab.symbols import resolve
    names = {}
    lp = Path("state/latest.json")
    if lp.exists():
        for d in json.loads(lp.read_text()).values():
            names[d["key"]] = (d["name"], d["exchange"])
    out = []
    for f in sorted(Path("reports_lab").glob("lab_*_summary.json")):
        try:
            s = json.loads(f.read_text())
        except Exception:
            continue
        stem = f.name[:-len("_summary.json")]
        m = re.match(r"lab_(.+)_([\d.]+)(points|pct)_(pre_open|after_close)$", stem)
        if not m:
            continue
        key, amt, unit, timing = m.groups()
        name, ex = names.get(key) or s.get("name_exchange") or (None, None)
        if not name:     # older reports: derive a readable name from the key
            base, _, exch = key.rpartition("_")
            if exch in ("NSE", "BSE"):
                inst = resolve(base, exch); name, ex = inst.name, inst.exchange
            else:
                name, ex = {"NIFTY50": ("Nifty 50", "NSE"), "BSESENSEX": ("BSE Sensex", "BSE"),
                            "NIFTYBANK": ("Nifty Bank", "NSE")}.get(key, (key, ""))
        is_stock = "_" in key
        thr = (f"{amt}%" if unit == "pct" else (f"₹{amt}" if is_stock else f"{amt} points"))
        big = s.get("share_within_X", 0) > 0.5       # most days stay inside the band: judge up/down/within calls
        if big:
            acc, naive, racc, rnaive = s["three_way_accuracy"], s["three_way_always_most_common"], None, None
        else:
            c = s["confirm_2023_on"]
            acc, naive = s["direction_accuracy"], max(s["always_up"], 1 - s["always_up"])
            racc, rnaive = c["direction_accuracy"], max(c["always_up"], 1 - c["always_up"])
        passed = (acc > naive + 0.02) if big else (racc > rnaive + 0.02)
        out.append({"id": stem, "report": f"/reports/{stem}.html", "period": s["period"], "sessions": s["sessions"],
                    "name": name, "exchange": ex, "threshold": thr, "timing": timing, "big_move": big,
                    "accuracy": acc, "naive": naive, "recent_accuracy": racc, "recent_naive": rnaive,
                    "placebo": s.get("placebo_direction_accuracy"), "passed": bool(passed),
                    "label": f"{name} ({ex}) · moves of ±{thr}", "calibration": s.get("calibration")})
    return out


def watch_quotes(live: bool = False) -> dict:
    """Price, change and 52-week figures for everything on the list (and anything asked about)."""
    from . import market as MK
    items = []
    seen = set()
    lp = Path("state/latest.json")
    entries = list(json.loads(lp.read_text()).values()) if lp.exists() else []
    for e in entries:
        k = e["key"]
        if k in seen:
            continue
        seen.add(k)
        info = MK.instrument_info(e.get("query") or e["name"], e["exchange"], False)
        if info:
            items.append({k2: info.get(k2) for k2 in ("key", "ticker", "name", "exchange", "kind", "ltp", "change", "pct", "prev_close",
                                                      "date", "spark", "high_52w", "low_52w", "live", "volume")})
    if live and items:
        from .feeds import FEEDS
        lq = FEEDS.quotes([i["ticker"] for i in items], load_settings())
        items = [MK.apply_live(i, lq.get(i["ticker"])) for i in items]
        s = load_settings()
        if (s.get("alerts") or {}).get("price"):
            try:
                from ..alerts import check_prices
                from ..lab.symbols import resolve
                from ..notify import config_from_env, send_message
                fired = check_prices({i["key"]: i for i in items if i.get("live")}, s["alerts"],
                                     lambda sym, ex: resolve(sym, ex).key)
                if fired:
                    send_message({**config_from_env(), **s.get("notify", {})}, "Market Brain price alert",
                                 "\n".join(f["text"] for f in fired))
            except Exception:
                pass
    return {"items": {i["key"]: i for i in items}, "movers": MK.movers(items)}


def status() -> dict:
    from ..lab.data import RAW
    files = sorted(RAW.glob("*.csv")) if RAW.exists() else []
    last = {}
    for f in files:
        try:
            with open(f, "rb") as fh:
                fh.seek(max(0, f.stat().st_size - 200)); tail = fh.read().decode(errors="ignore").strip().splitlines()[-1]
            last[f.stem] = tail.split(",")[0]
        except Exception:
            pass
    return {"version": "1.0", "android": bool(os.environ.get("MB_ANDROID")), "cwd": str(Path.cwd()),
            "data_files": last, "jobs_running": [{k: j[k] for k in ("id", "kind", "status", "progress")} for j in JOBS.running()],
            "settings": public_settings(), "time": time.strftime("%Y-%m-%d %H:%M")}


# ----------------------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "MarketBrain/1.0"

    def log_message(self, *a):
        pass

    def _send(self, code: int, body: bytes, ctype: str, cache=False):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=300" if cache else "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, default=str).encode(), "application/json; charset=utf-8")

    def _file(self, path: Path):
        if not path.exists() or not path.is_file():
            return self._json({"error": "not found"}, 404)
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.suffix == ".webmanifest":
            ctype = "application/manifest+json"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        self._send(200, path.read_bytes(), ctype, cache=path.suffix in (".png", ".svg"))

    def _remote(self) -> bool:
        """True for visitors coming through the internet (tunnel) rather than this PC or the home Wi-Fi."""
        if self.headers.get("Cf-Connecting-Ip") or self.headers.get("X-Forwarded-For") or self.headers.get("Tailscale-User-Login"):
            return True
        ip = self.client_address[0]
        try:
            a = ipaddress.ip_address(ip)
            return not (a.is_loopback or a.is_private or a.is_link_local)
        except ValueError:
            return True

    def _allowed(self, path: str) -> bool:
        if not self._remote() or path in ("/login", "/api/login", "/manifest.webmanifest", "/icon-192.png", "/icon-512.png"):
            return True
        if not load_settings().get("access_pin_hash"):
            return False
        ck = self.headers.get("Cookie") or ""
        tok = next((c.split("=", 1)[1] for c in ck.split("; ") if c.startswith("mb_auth=")), "")
        return _hm.compare_digest(tok, session_token())

    def _deny(self, path: str):
        if path.startswith("/api/"):
            return self._json({"error": "login needed"}, 401)
        self.send_response(302); self.send_header("Location", "/login"); self.end_headers()

    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query); p = u.path
        if not self._allowed(p):
            return self._deny(p)
        if p == "/login":
            return self._send(200, LOGIN_HTML.replace("{{NOPIN}}", "" if load_settings().get("access_pin_hash") else
                              "<p class=w>No PIN is set yet. On the PC, open Settings → Access from anywhere and set a PIN first.</p>").encode(),
                              "text/html; charset=utf-8")
        try:
            if p in ("/", "/index.html"):
                return self._file(STATIC / "index.html")
            if p in ("/manifest.webmanifest", "/sw.js", "/icon-192.png", "/icon-512.png", "/icon.svg", "/classic.html", "/apple-touch-icon.png", "/favicon-32.png", "/wordmark-light.svg", "/wordmark-dark.svg"):
                return self._file(STATIC / p.lstrip("/"))
            if p.startswith("/reports/"):
                name = Path(p).name
                return self._file(Path("reports_lab") / name)
            if p == "/api/status":
                return self._json(status())
            if p == "/api/latest":
                lp = Path("state/latest.json")
                return self._json(list(json.loads(lp.read_text()).values()) if lp.exists() else [])
            if p == "/api/review":
                return self._json(review_rows())
            if p == "/api/backtests":
                return self._json(backtest_list())
            if p == "/api/settings":
                return self._json(public_settings())
            if p == "/api/job":
                j = JOBS.jobs.get((q.get("id") or [""])[0])
                return self._json(j or {"error": "unknown job"}, 200 if j else 404)
            if p == "/api/alerts":
                from ..alerts import recent
                return self._json(recent())
            if p == "/api/guesses":
                return self._json(guess_rows())
            if p == "/api/strategy":
                from ..lab import strategy as ST
                stem = (q.get("stem") or [""])[0]
                if stem:
                    sp = Path("reports_lab") / f"strategy_{Path(stem).name}.json"
                    return self._json(json.loads(sp.read_text()) if sp.exists() else {})
                return self._json(ST.index())
            if p in ("/api/history", "/api/history_index"):
                from . import history as HI
                lp = Path("state/latest.json")
                latest = list(json.loads(lp.read_text()).values()) if lp.exists() else []
                if p == "/api/history_index":
                    return self._json({"items": HI.index(latest), "reasons": HI.reasons_json(), "goal": HI.GOAL})
                key = (q.get("key") or [""])[0]
                d = next((x for x in latest if x.get("key") == key), None)
                return self._json((HI.build(d) if d else None) or {})
            if p == "/api/sync":
                from . import sync as SY
                from .. import ota as OTA
                if (q.get("now") or [""])[0] == "1":
                    return self._json(SY.pull(OTA.update_repo(load_settings())))
                return self._json(SY.status())
            if p == "/api/scorecard":
                from . import scorecard as SC
                lp = Path("state/latest.json")
                latest = list(json.loads(lp.read_text()).values()) if lp.exists() else []
                return self._json(SC.build(latest, review_rows()))
            if p == "/api/version":
                from .. import ota as OTA
                if (q.get("check") or ["0"])[0] == "1":
                    return self._json({**OTA.check(load_settings()), "android": bool(os.environ.get("MB_ANDROID"))})
                return self._json({"version": OTA.current_version(), "repo": OTA.update_repo(load_settings()),
                                   "android": bool(os.environ.get("MB_ANDROID"))})
            if p in ("/api/board", "/api/vsmarket"):
                from . import boards as BD
                lp = Path("state/latest.json")
                latest = list(json.loads(lp.read_text()).values()) if lp.exists() else []
                if p == "/api/board":
                    return self._json({**BD.board(latest), "against": BD.against_list(latest)})
                key = (q.get("key") or [""])[0]
                d = next((x for x in latest if x.get("key") == key), None)
                return self._json((BD.vs_market(d, latest) if d else None) or {})
            if p == "/api/premarket":
                from .. import premarket as PRE
                from .feeds import FEEDS
                key = Path((q.get("key") or ["NIFTY50"])[0]).name
                live = None
                if (q.get("live") or ["0"])[0] == "1" and load_settings().get("live_prices", True):
                    try:
                        live = FEEDS.quotes(PRE.live_tickers(), load_settings())
                    except Exception:
                        live = None
                return self._json(PRE.build(key, live=live))
            if p == "/api/learning":
                lp, gp = Path("state/learning.json"), Path("state/learning_log.json")
                return self._json({"profiles": json.loads(lp.read_text()) if lp.exists() else {},
                                   "log": json.loads(gp.read_text())[-60:] if gp.exists() else []})
            if p == "/api/weekly":
                wp = Path("state/weekly/latest.json")
                return self._json(json.loads(wp.read_text()) if wp.exists() else {})
            if p == "/api/access":
                return self._json({"pin_set": bool(load_settings().get("access_pin_hash")), "remote": self._remote()})
            if p == "/api/feeds":
                from .feeds import FEEDS
                return self._json(FEEDS.status(load_settings()))
            if p in ("/api/strip", "/api/watch", "/api/quote", "/api/candles"):
                from . import market as MK
                live = (q.get("live") or ["0"])[0] == "1" and load_settings().get("live_prices", True)
                if p == "/api/strip":
                    return self._json(MK.strip(live))
                if p == "/api/watch":
                    return self._json(watch_quotes(live))
                sym, ex = (q.get("symbol") or [""])[0], (q.get("exchange") or ["NSE"])[0]
                if p == "/api/quote":
                    r = MK.instrument_info(sym, ex, live)
                else:
                    r = MK.candles(sym, ex, (q.get("range") or ["6M"])[0])
                return self._json(r or {"error": "no data for this symbol yet - run a forecast or 10-year test first"}, 200 if r else 404)
            if p == "/api/symbols":
                from ..lab.symbols import INDEX_ALIASES, STOCK_ALIASES
                return self._json({"indices": sorted({v[2] for v in INDEX_ALIASES.values()}),
                                   "stocks": sorted(STOCK_ALIASES.keys())})
            return self._json({"error": "not found"}, 404)
        except Exception as e:
            return self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            body = {}
        if u.path == "/api/login":
            ip = self.headers.get("Cf-Connecting-Ip") or self.client_address[0]
            recent_fails = [t for t in _FAILS.get(ip, []) if time.time() - t < 600]
            if len(recent_fails) >= 5:
                return self._json({"error": "too many tries - wait 10 minutes"}, 429)
            h = load_settings().get("access_pin_hash")
            if h and _hm.compare_digest(_pin_hash(str(body.get("pin", ""))), h):
                self.send_response(200); self.send_header("Content-Type", "application/json")
                self.send_header("Set-Cookie", f"mb_auth={session_token()}; Path=/; HttpOnly; SameSite=Strict; Secure; Max-Age=2592000")
                self.end_headers(); self.wfile.write(b'{"ok": true}'); return
            _FAILS[ip] = recent_fails + [time.time()]
            return self._json({"error": "wrong PIN"}, 403)
        if not self._allowed(u.path):
            return self._deny(u.path)
        try:
            if u.path == "/api/pin":
                if self._remote():
                    return self._json({"error": "the PIN can only be changed on the PC itself"}, 403)
                return self._json(set_pin(body.get("pin", "")))
            if u.path == "/api/guess":
                r = save_guess(body)
                return self._json(r, 400 if "error" in r else 200)
            if u.path == "/api/settings":
                return self._json(public_settings() if save_settings(body) else {})
            kinds = {"/api/forecast": "forecast", "/api/daily": "daily", "/api/backtest": "backtest",
                     "/api/notify/test": "notify_test", "/api/weekly": "weekly",
                     "/api/strategy": "strategy", "/api/update": "update"}
            if u.path in kinds:
                if kinds[u.path] == "update" and self._remote() and not os.environ.get("MB_ANDROID"):
                    return self._json({"error": "Updates can only be installed from the PC itself."}, 403)
                if kinds[u.path] in ("forecast", "backtest") and not str(body.get("symbol", "")).strip():
                    return self._json({"error": "Please type a stock or index name."}, 400)
                return self._json({"job": JOBS.submit(kinds[u.path], body)})
            return self._json({"error": "not found"}, 404)
        except Exception as e:
            return self._json({"error": f"{type(e).__name__}: {e}"}, 500)


LOGIN_HTML = """<!DOCTYPE html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Market Brain - sign in</title><style>body{margin:0;min-height:100vh;display:grid;place-items:center;background:#070c18;color:#e8eef8;font:15px Segoe UI,system-ui,sans-serif}
form{background:#111a2e;border:1px solid #ffffff1a;border-radius:20px;padding:28px;width:min(340px,90vw)}h1{font-size:20px;margin:0 0 6px}
input{width:100%;box-sizing:border-box;padding:12px;border-radius:12px;border:1px solid #ffffff2a;background:#0b1220;color:inherit;font-size:20px;letter-spacing:.3em;text-align:center;margin:14px 0}
button{width:100%;padding:12px;border:0;border-radius:12px;background:linear-gradient(135deg,#3b82f6,#6366f1);color:#fff;font-weight:600;font-size:15px}
.e{color:#fb7185;min-height:20px;font-size:13px}.w{color:#fcd34d;font-size:13px}p{color:#94a4bd;font-size:13px}</style></head>
<body><form id=f><h1>Market Brain</h1><p>Enter your PIN to open the app from outside your home network.</p>{{NOPIN}}
<input id=p type=password inputmode=numeric autocomplete=current-password placeholder="••••••"><button>Open</button><div class=e id=e></div></form>
<script>f.onsubmit=async ev=>{ev.preventDefault();const r=await fetch('/api/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({pin:p.value})});
if(r.ok)location.href='/';else e.textContent=(await r.json()).error||'wrong PIN'}</script></body></html>"""

JOBS: Jobs | None = None


def lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(("10.255.255.255", 1)); ip = s.getsockname()[0]; s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def main(host: str | None = None, port: int | None = None, lan: bool = False, open_browser: bool = False):
    global JOBS
    data_dir = os.environ.get("MB_DATA_DIR")
    if data_dir:
        Path(data_dir).mkdir(parents=True, exist_ok=True)
        os.chdir(data_dir)
    if os.environ.get("MB_ANDROID"):
        os.environ.setdefault("MB_SINGLE_PROCESS", "1")
    host = host or os.environ.get("MB_HOST") or ("0.0.0.0" if lan else "127.0.0.1")
    port = int(port or os.environ.get("MB_PORT") or 8790)
    JOBS = Jobs()
    try:                                   # same forecasts and track record as every other device (read-only pull)
        from . import sync as SY
        from .. import ota as OTA
        SY.start_background(lambda: OTA.update_repo(load_settings()) if load_settings().get("cloud_sync", True) else "")
    except Exception as e:
        print("shared-results sync off:", e)
    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"Market Brain is running:  http://127.0.0.1:{port}")
    if host == "0.0.0.0":
        print(f"On your phone (same Wi-Fi): http://{lan_ip()}:{port}")
    print("Research and paper testing only - not investment advice. Close this window to stop.")
    if open_browser:
        import webbrowser
        threading.Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    srv.serve_forever()


if __name__ == "__main__":
    main()
