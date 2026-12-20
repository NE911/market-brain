"""Robust live prices from several sources (display only - forecasts always use daily closes).

Design (why it holds up):
1. Several sources in priority order. Angel One SmartAPI (real time, your own account) first when set
   up, then Yahoo Finance (free, no account), then the last close on disk. A price is never missing.
2. Circuit breaker per source. After 3 failures in a row a source is rested for 5 minutes, so one broken
   source cannot slow the app down; it is retried automatically afterwards.
3. Rate limits respected. Angel's quote API: up to 50 symbols per call, about 1 call per second; the
   manager batches and spaces calls. Results are cached for 20 seconds, so many open screens do not
   multiply requests.
4. Stale-price check. During market hours a quote older than 10 minutes is marked stale and the next
   source is tried.
5. Cross-check. When two sources answer for the same symbol, their prices are compared; a gap over
   0.5% is flagged on screen instead of silently picking one.
6. Transparency. Every price carries its source and age ("Angel · live", "Yahoo · 2 min", "Close 18 Dec").
7. Read-only. Only the login and market-data endpoints are called. Credentials stay in
   state/settings.json on this PC, are masked in the app and are never exported.
8. Separation. Live prices are only shown; the forecasting models never see intraday data, so the
   10-year tests stay free of look-ahead.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import socket
import struct
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
UA = {"User-Agent": "Mozilla/5.0"}


def market_open(now: datetime | None = None) -> bool:
    n = (now or datetime.now(IST)).astimezone(IST)
    m = n.hour * 60 + n.minute
    return n.weekday() < 5 and 9 * 60 <= m <= 15 * 60 + 40


def totp(secret_b32: str, at: float | None = None, step: int = 30, digits: int = 6) -> str:
    """RFC 6238 one-time code from the secret shown on Angel's 'enable TOTP' page (no extra package)."""
    key = base64.b32decode(secret_b32.replace(" ", "").upper() + "=" * (-len(secret_b32.replace(" ", "")) % 8))
    counter = int((at if at is not None else time.time()) // step)
    h = hmac.new(key, struct.pack(">Q", counter), hashlib.sha1).digest()
    o = h[-1] & 0x0F
    code = (struct.unpack(">I", h[o:o + 4])[0] & 0x7FFFFFFF) % (10 ** digits)
    return str(code).zfill(digits)


class Source:
    name = "base"

    def __init__(self):
        self.ok = 0; self.fail = 0; self.streak = 0; self.rest_until = 0.0
        self.last_error = ""; self.last_ok = 0.0; self.latency_ms = None

    def available(self) -> bool:
        return time.time() >= self.rest_until

    def _good(self, t0):
        self.ok += 1; self.streak = 0; self.last_ok = time.time(); self.latency_ms = int((time.time() - t0) * 1000)

    def _bad(self, err):
        self.fail += 1; self.streak += 1; self.last_error = str(err)[:160]
        if self.streak >= 3:
            self.rest_until = time.time() + 300

    def status(self) -> dict:
        return {"name": self.name, "ok": self.ok, "fail": self.fail, "resting": not self.available(),
                "rest_seconds": max(0, int(self.rest_until - time.time())), "last_error": self.last_error,
                "last_ok": datetime.fromtimestamp(self.last_ok, IST).isoformat(timespec="seconds") if self.last_ok else None,
                "latency_ms": self.latency_ms}

    def fetch(self, tickers: list[str]) -> dict:
        raise NotImplementedError


class YahooSource(Source):
    name = "Yahoo"

    def _one(self, t: str) -> tuple[str, dict | None]:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(t)}?range=1d&interval=5m"
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=6) as r:
            res = json.load(r)["chart"]["result"][0]
        m = res["meta"]
        price = m.get("regularMarketPrice"); prev = m.get("chartPreviousClose") or m.get("previousClose")
        if not price:
            return t, None
        return t, {"ltp": float(price), "prev_close": float(prev) if prev else None, "time": m.get("regularMarketTime"),
                   "high": m.get("regularMarketDayHigh"), "low": m.get("regularMarketDayLow")}

    def fetch(self, tickers):
        t0 = time.time(); out = {}; errs = 0; last = None
        with ThreadPoolExecutor(max_workers=4) as ex:
            for fut in [ex.submit(self._one, t) for t in tickers]:
                try:
                    t, q = fut.result()
                    if q:
                        out[t] = q
                except Exception as e:
                    errs += 1; last = e
        if out:
            self._good(t0)
        elif tickers:
            self._bad(last or "no data")
        return out


class AngelSource(Source):
    """Angel One SmartAPI: login with client code + MPIN + TOTP, then the /quote endpoint (FULL mode)."""
    name = "Angel One"
    BASE = "https://apiconnect.angelbroking.com"
    SCRIP_URL = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
    INDEX_NAMES = {"^NSEI": ("NSE", "Nifty 50"), "^NSEBANK": ("NSE", "Nifty Bank"), "^BSESN": ("BSE", "SENSEX"),
                   "^CNXIT": ("NSE", "Nifty IT"), "^CNXPHARMA": ("NSE", "Nifty Pharma"), "^CNXAUTO": ("NSE", "Nifty Auto"),
                   "^CNXFMCG": ("NSE", "Nifty FMCG"), "^CNXMETAL": ("NSE", "Nifty Metal"),
                   "^CNXPSUBANK": ("NSE", "Nifty PSU Bank"), "^INDIAVIX": ("NSE", "India VIX")}
    FALLBACK_TOKENS = {"^NSEI": ("NSE", "99926000"), "^NSEBANK": ("NSE", "99926009"), "^BSESN": ("BSE", "99919000")}

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg; self.jwt = None; self.jwt_day = None; self.logins_today = 0; self.tokens: dict = {}
        self._last_call = 0.0; self._lock = threading.Lock()

    def configured(self) -> bool:
        return all(self.cfg.get(k) for k in ("api_key", "client_code", "mpin", "totp_secret"))

    def _headers(self, auth=True):
        try:
            ip = socket.gethostbyname(socket.gethostname())
        except Exception:
            ip = "127.0.0.1"
        h = {"Content-Type": "application/json", "Accept": "application/json", "X-UserType": "USER", "X-SourceID": "WEB",
             "X-ClientLocalIP": ip, "X-ClientPublicIP": ip, "X-MACAddress": "00:00:00:00:00:00",
             "X-PrivateKey": self.cfg.get("api_key", "")}
        if auth and self.jwt:
            h["Authorization"] = f"Bearer {self.jwt}"
        return h

    def _post(self, path, body, auth=True):
        with self._lock:                                  # ~1 request per second
            wait = 1.05 - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            req = urllib.request.Request(self.BASE + path, data=json.dumps(body).encode(), headers=self._headers(auth), method="POST")
            try:
                with urllib.request.urlopen(req, timeout=8) as r:
                    return json.load(r)
            finally:
                self._last_call = time.time()

    def login(self):
        today = datetime.now(IST).date()
        if self.jwt and self.jwt_day == today:
            return
        if self.logins_today >= 3 and self.jwt_day == today:
            raise RuntimeError("login attempts paused for today (protects your account from lock-out)")
        self.logins_today = self.logins_today + 1 if self.jwt_day == today else 1
        r = self._post("/rest/auth/angelbroking/user/v1/loginByPassword",
                       {"clientcode": self.cfg["client_code"], "password": self.cfg["mpin"],
                        "totp": totp(self.cfg["totp_secret"])}, auth=False)
        if not r.get("status"):
            raise RuntimeError(f"Angel login failed: {r.get('message')} ({r.get('errorcode')})")
        self.jwt = r["data"]["jwtToken"]; self.jwt_day = today

    def _load_tokens(self, tickers):
        """Symbol tokens from Angel's instrument list, cached on disk for a day (the list is large and
        sometimes unavailable, so the cached copy keeps things working)."""
        cache = Path("state/angel_scrips.json")
        if not cache.exists() or time.time() - cache.stat().st_mtime > 86400:
            try:
                req = urllib.request.Request(self.SCRIP_URL, headers=UA)
                with urllib.request.urlopen(req, timeout=30) as r:
                    data = json.load(r)
                keep = [{"t": d["token"], "s": d["symbol"], "n": d["name"], "e": d["exch_seg"], "i": d.get("instrumenttype", "")}
                        for d in data if d.get("exch_seg") in ("NSE", "BSE") and (d["symbol"].endswith("-EQ") or d.get("instrumenttype") == "AMXIDX")]
                cache.parent.mkdir(exist_ok=True); cache.write_text(json.dumps(keep))
            except Exception:
                pass
        rows = json.loads(cache.read_text()) if cache.exists() else []
        for t in tickers:
            if t in self.tokens:
                continue
            if t in self.INDEX_NAMES:
                ex, nm = self.INDEX_NAMES[t]
                hit = next((r for r in rows if r["e"] == ex and r["i"] == "AMXIDX" and r["n"].lower() == nm.lower()), None) or \
                      next((r for r in rows if r["e"] == ex and r["i"] == "AMXIDX" and r["s"].lower() == nm.lower()), None)
                if hit:
                    self.tokens[t] = (ex, hit["t"])
                elif t in self.FALLBACK_TOKENS:
                    self.tokens[t] = self.FALLBACK_TOKENS[t]
            elif t.endswith(".NS") or t.endswith(".BO"):
                ex = "NSE" if t.endswith(".NS") else "BSE"; sym = t[:-3]
                hit = next((r for r in rows if r["e"] == ex and r["s"] in (f"{sym}-EQ", sym)), None)
                if hit:
                    self.tokens[t] = (ex, hit["t"])

    def fetch(self, tickers):
        if not self.configured():
            return {}
        t0 = time.time()
        try:
            self.login()
            self._load_tokens(tickers)
            want = [t for t in tickers if t in self.tokens]
            out = {}
            for i in range(0, len(want), 50):
                chunk = want[i:i + 50]; ex_tok: dict = {}
                back = {}
                for t in chunk:
                    ex, tok = self.tokens[t]; ex_tok.setdefault(ex, []).append(tok); back[(ex, tok)] = t
                r = self._post("/rest/secure/angelbroking/market/v1/quote/", {"mode": "FULL", "exchangeTokens": ex_tok})
                if not r.get("status"):
                    if str(r.get("errorcode", "")).startswith("AG8"):   # token expired -> log in again next time
                        self.jwt = None
                    raise RuntimeError(f"{r.get('message')} ({r.get('errorcode')})")
                for q in (r.get("data") or {}).get("fetched", []):
                    t = back.get((q.get("exchange"), str(q.get("symbolToken"))))
                    if not t or not q.get("ltp"):
                        continue
                    ts = q.get("exchFeedTime") or q.get("exchTradeTime")
                    try:
                        epoch = datetime.strptime(ts, "%d-%b-%Y %H:%M:%S").replace(tzinfo=IST).timestamp() if ts else None
                    except Exception:
                        epoch = None
                    out[t] = {"ltp": float(q["ltp"]), "prev_close": float(q["close"]) if q.get("close") else None, "time": epoch,
                              "high": q.get("high"), "low": q.get("low"), "volume": q.get("tradeVolume"),
                              "high_52w": q.get("52WeekHigh"), "low_52w": q.get("52WeekLow")}
            self._good(t0)
            return out
        except Exception as e:
            self._bad(e)
            return {}


class FeedManager:
    def __init__(self):
        self.yahoo = YahooSource(); self.angel = AngelSource({}); self.cache: dict = {}; self.lock = threading.Lock()
        self.mismatches: dict = {}

    def configure(self, settings: dict):
        a = (settings.get("feeds") or {}).get("angel") or {}
        if a != self.angel.cfg:
            self.angel = AngelSource(a)

    def sources(self, settings: dict) -> list[Source]:
        self.configure(settings)
        order = (settings.get("feeds") or {}).get("order") or ["angel", "yahoo"]
        out = []
        for k in order:
            s = self.angel if k == "angel" else self.yahoo if k == "yahoo" else None
            if s is None or (s is self.angel and not s.configured()):
                continue
            out.append(s)
        return out

    def quotes(self, tickers: list[str], settings: dict) -> dict:
        """Best available live quote for each ticker, with source, age and stale/mismatch flags."""
        now = time.time(); res = {}
        need = [t for t in tickers if not (t in self.cache and now - self.cache[t][0] < 20)]
        for t in tickers:
            if t not in need:
                res[t] = self.cache[t][1]
        is_open = market_open()
        got_by: dict = {}
        for src in self.sources(settings):
            if not need or not src.available():
                continue
            got = src.fetch(need)
            for t, q in got.items():
                age = (now - q["time"]) if q.get("time") else None
                stale = bool(is_open and age is not None and age > 600)
                got_by.setdefault(t, []).append((src.name, q))
                if not stale or t not in res:
                    res[t] = {**q, "source": src.name, "age_sec": int(age) if age is not None else None, "stale": stale}
            need = [t for t in need if t not in res or res[t]["stale"]]
        # cross-check: if the primary answered, ask Yahoo for a few indices now and then and compare
        if self.angel.configured() and self.yahoo.available() and int(now) % 300 < 60:
            check = [t for t in tickers if t.startswith("^") and res.get(t, {}).get("source") == "Angel One"][:3]
            if check:
                for t, q in self.yahoo.fetch(check).items():
                    a = res[t]["ltp"]; gap = abs(q["ltp"] / a - 1) if a else 0
                    self.mismatches[t] = {"gap": gap, "yahoo": q["ltp"], "angel": a, "at": int(now)}
        for t, v in res.items():
            mm = self.mismatches.get(t)
            if mm and now - mm["at"] < 900 and mm["gap"] > 0.005:
                v["mismatch"] = mm
            self.cache[t] = (now, v)
        return res

    def status(self, settings: dict) -> dict:
        self.configure(settings)
        return {"market_open": market_open(), "order": [s.name for s in self.sources(settings)] + ["Last close"],
                "angel_configured": self.angel.configured(), "sources": [self.angel.status(), self.yahoo.status()],
                "mismatches": self.mismatches}


FEEDS = FeedManager()
