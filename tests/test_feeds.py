"""Live-price feed: fallback order, circuit breaker, stale check, Angel parsing, one-time codes."""
import time
import unittest

from brain.web import feeds as F


class Fake(F.Source):
    def __init__(self, name, data=None, fail=False, age=0):
        super().__init__(); self.name = name; self.data = data or {}; self.do_fail = fail; self.age = age; self.calls = 0

    def fetch(self, tickers):
        self.calls += 1
        t0 = time.time()
        if self.do_fail:
            self._bad("down"); return {}
        self._good(t0)
        return {t: {"ltp": v, "prev_close": v - 1, "time": time.time() - self.age} for t, v in self.data.items() if t in tickers}


class TestFeeds(unittest.TestCase):
    def mgr(self, srcs):
        m = F.FeedManager()
        m.sources = lambda settings: srcs
        return m

    def test_fallback_to_second_source(self):
        a = Fake("A", fail=True); b = Fake("B", {"^NSEI": 100.0})
        q = self.mgr([a, b]).quotes(["^NSEI"], {})
        self.assertEqual(q["^NSEI"]["source"], "B"); self.assertEqual(q["^NSEI"]["ltp"], 100.0)

    def test_circuit_breaker_rests_failing_source(self):
        a = Fake("A", fail=True); b = Fake("B", {"X": 1.0})
        m = self.mgr([a, b])
        for _ in range(3):
            m.cache.clear(); m.quotes(["X"], {})
        self.assertFalse(a.available())
        calls = a.calls; m.cache.clear(); m.quotes(["X"], {})
        self.assertEqual(a.calls, calls)            # not called while resting

    def test_stale_quote_falls_through_when_market_open(self):
        orig = F.market_open
        F.market_open = lambda now=None: True
        try:
            a = Fake("A", {"X": 1.0}, age=3600); b = Fake("B", {"X": 2.0}, age=10)
            q = self.mgr([a, b]).quotes(["X"], {})
            self.assertEqual(q["X"]["source"], "B"); self.assertFalse(q["X"]["stale"])
        finally:
            F.market_open = orig

    def test_cache_avoids_repeat_calls(self):
        b = Fake("B", {"X": 1.0}); m = self.mgr([b])
        m.quotes(["X"], {}); m.quotes(["X"], {})
        self.assertEqual(b.calls, 1)

    def test_totp_rfc6238(self):
        self.assertEqual(F.totp("GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ", at=59, digits=8), "94287082")

    def test_angel_parsing(self):
        a = F.AngelSource({"api_key": "k", "client_code": "c", "mpin": "1234", "totp_secret": "GEZDGNBVGY3TQOJQ"})
        a.tokens = {"^NSEI": ("NSE", "99926000"), "RELIANCE.NS": ("NSE", "2885")}
        a.jwt = "x"; a.jwt_day = F.datetime.now(F.IST).date()
        a._load_tokens = lambda t: None
        a._post = lambda path, body, auth=True: {"status": True, "data": {"fetched": [
            {"exchange": "NSE", "symbolToken": "99926000", "ltp": 25800.5, "close": 25728.55, "high": 25850, "low": 25700,
             "exchFeedTime": "21-Dec-2026 10:15:00"},
            {"exchange": "NSE", "symbolToken": "2885", "ltp": 1250.0, "close": 1246.0}], "unfetched": []}}
        q = a.fetch(["^NSEI", "RELIANCE.NS"])
        self.assertAlmostEqual(q["^NSEI"]["ltp"], 25800.5); self.assertEqual(q["RELIANCE.NS"]["prev_close"], 1246.0)
        self.assertIsNotNone(q["^NSEI"]["time"])


if __name__ == "__main__":
    unittest.main()
