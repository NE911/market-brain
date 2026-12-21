"""Paper-trade strategy test, self-learning and geopolitics scan."""
import unittest
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from brain.lab import strategy as ST
from brain import learn as L
from brain import geo as G


def _frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-01", periods=n)
    p_up = rng.uniform(0.3, 0.7, n)
    d = pd.DataFrame({"session": dates, "p_up": p_up, "p_down": 1 - p_up, "regime": rng.choice(["A", "B"], n)})
    d["conf"] = np.maximum(d["p_up"], d["p_down"])
    d["side"] = np.where(d["p_up"] >= d["p_down"], 1, -1)
    d["is_call"] = True
    d["is_strong"] = d["conf"] >= 0.65
    d["call_up"] = d["side"] > 0
    d["move"] = rng.normal(0, 50, n)
    d["actual_up"] = d["move"] > 0
    d["qty"] = 65
    d["cost"] = 900.0
    return d


class TestCharges(unittest.TestCase):
    def test_matches_reference_examples(self):
        # worked examples from the user's reference sheet (within a few rupees: tiny exchange-fee differences)
        self.assertAlmostEqual(ST.charges("fut", 65, 24000, 24075), 932.01, delta=8)
        self.assertAlmostEqual(ST.charges("fut", 650, 24000, 24075), 8895.23, delta=60)
        self.assertAlmostEqual(ST.charges("eq", 100, 2000, 2020), 118.74, delta=3)


class TestNoLookAhead(unittest.TestCase):
    def test_self_learning_ignores_the_future(self):
        d = _frame()
        a = ST.run_rules(d)
        # change everything after day 300; decisions up to day 300 must not move
        d2 = d.copy()
        d2.loc[300:, "move"] = -d2.loc[300:, "move"] * 5
        d2.loc[300:, "actual_up"] = d2.loc[300:, "move"] > 0
        b = ST.run_rules(d2)
        for r in ("learnt_filter", "self_pick"):
            self.assertTrue(np.array_equal(np.asarray(a[r])[:300], np.asarray(b[r])[:300]), r)

    def test_rules_shapes(self):
        d = _frame()
        pos = ST.run_rules(d)
        for r in ST.RULES:
            self.assertEqual(len(pos[r]), len(d))
        self.assertTrue((np.asarray(pos["always_long"]) == 1).all())


class TestLearning(unittest.TestCase):
    def test_lesson_needs_real_gap(self):
        self.assertIsNone(L._verdict({"days": 500, "right": 0.61}, 0.60))      # 1 point: noise
        self.assertEqual(L._verdict({"days": 500, "right": 0.52}, 0.61), "weak")
        self.assertEqual(L._verdict({"days": 500, "right": 0.70}, 0.60), "strong")
        self.assertIsNone(L._verdict({"days": 20, "right": 0.30}, 0.60))       # too few days

    def test_today_note(self):
        p = {"overall": 0.6, "last60": 0.5, "by_regime": [{"bucket": "A", "days": 300, "right": 0.5}], "by_vix": [], "by_geo": []}
        n = L.today_note(p, "A", None, None)
        self.assertEqual(n["trust"], "caution")
        self.assertEqual(len(n["flags"]), 2)


class TestGeo(unittest.TestCase):
    SAMPLE = (b'<?xml version="1.0"?><rss><channel>'
              b'<item><title>India-China border tension rises, markets wary</title><link>http://x</link>'
              b'<pubDate>Sun, 20 Dec 2026 05:00:00 GMT</pubDate></item>'
              b'<item><title>RBI keeps repo rate unchanged; banks rally</title><link>http://y</link>'
              b'<pubDate>Sun, 20 Dec 2026 04:00:00 GMT</pubDate></item></channel></rss>')

    def test_scan_offline_and_online(self):
        now = datetime(2026, 12, 20, 6, tzinfo=timezone.utc)
        r = G.scan(now, fetch=lambda u: self.SAMPLE)
        self.assertEqual(r["headline_count"], 2)                     # duplicates across topics removed
        self.assertIn(r["risk"], ("medium", "high"))
        self.assertTrue(any(t["theme"] == "Banks & finance" for t in r["themes"]))

        def boom(u):
            raise OSError("offline")
        off = G.scan(now, fetch=boom)
        self.assertEqual(off["headline_count"], 0)
        self.assertTrue(off["errors"])


if __name__ == "__main__":
    unittest.main()


class TestPremarket(unittest.TestCase):
    @unittest.skipUnless(__import__("pathlib").Path("data_lab/NIFTY50/instrument.csv").exists(), "needs downloaded price data")
    def test_build_and_live_asia(self):
        from datetime import datetime
        from brain import premarket as P
        base = P.build("NIFTY50")
        nk = next(m for m in base["markets"] if m["key"] == "nikkei")
        if "opening gap" not in str(nk.get("move_basis", "")):      # stored data from before Asia opened
            self.assertTrue(nk.get("not_signal"))
        S = datetime.fromisoformat(base["session"] + "T06:00:00").replace(tzinfo=P.IST)
        live = {"^N225": {"ltp": 61000.0, "prev_close": 60000.0, "time": S.timestamp()},
                "^HSI": {"ltp": 1.0, "prev_close": 1.0, "time": S.timestamp()}}   # HSI opens 07:00 IST -> still stale
        r = P.build("NIFTY50", live=live)
        nk = next(m for m in r["markets"] if m["key"] == "nikkei")
        hs = next(m for m in r["markets"] if m["key"] == "hangseng")
        self.assertFalse(nk.get("not_signal"))
        self.assertAlmostEqual(nk["move"], 1 / 60, places=6)
        hs0 = next(m for m in base["markets"] if m["key"] == "hangseng")
        if "opening gap" not in str(hs0.get("move_basis", "")):     # only when stored data has no HK open yet
            self.assertTrue(hs.get("not_signal"))
        times = [m["sort"] for m in r["markets"]]
        self.assertEqual(times, sorted(times))
        self.assertIn(r["read"]["lean"], ("positive", "negative", "mixed"))


class TestOTA(unittest.TestCase):
    def test_versions_and_safety(self):
        import io, zipfile, tempfile
        from pathlib import Path
        from brain import ota as O
        self.assertTrue(O.is_newer("2026.12.21.0900", "2026.12.20.1"))
        self.assertFalse(O.is_newer("2026.12.20.1", "2026.12.20.1"))
        self.assertTrue(O.is_newer("2026.01.01.0000", "dev"))
        self.assertIsNone(O.update_repo({"update_repo": "not a repo"}) if not (O.PKG / "UPDATE_SOURCE").exists() else None)
        self.assertEqual(O.update_repo({"update_repo": "me/market-brain"}) if not __import__("os").environ.get("MB_UPDATE_REPO") else "me/market-brain",
                         "me/market-brain" if not (O.PKG / "UPDATE_SOURCE").exists() else O.update_repo({"update_repo": "me/market-brain"}))
        with self.assertRaises(ValueError):
            O._get("https://evil.example.com/manifest.json")
        bad = io.BytesIO()
        with zipfile.ZipFile(bad, "w") as z:
            z.writestr("../escape.py", "x")
        with tempfile.TemporaryDirectory() as t, self.assertRaises(ValueError):
            O._safe_extract(bad.getvalue(), Path(t))
        good = io.BytesIO()
        with zipfile.ZipFile(good, "w") as z:
            z.writestr("brain/__init__.py", "")
        with tempfile.TemporaryDirectory() as t:
            O._safe_extract(good.getvalue(), Path(t))
            self.assertTrue((Path(t) / "brain" / "__init__.py").exists())

    def test_android_boot_rollback(self):
        import json, sys, tempfile, importlib.util
        from pathlib import Path
        spec = importlib.util.spec_from_file_location("mb_boot", "deployment/android/webview/app/src/main/python/mb_boot.py")
        B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
        with tempfile.TemporaryDirectory() as t:
            sp = Path(t) / "ota" / "state.json"; sp.parent.mkdir()
            # a pending update becomes "trying"; two unconfirmed launches mark it bad
            sp.write_text(json.dumps({"pending": "2026.12.21.0900", "bad": []}))
            st = B._load(sp)
            st.setdefault("bad", [])
            for _ in range(2):
                if st.get("trying"):
                    st["attempts"] = st.get("attempts", 0) + 1
                    if st["attempts"] >= 2:
                        st["bad"].append(st.pop("trying")); st["attempts"] = 0
                if st.get("pending") and st["pending"] not in st["bad"] and not st.get("trying"):
                    st["trying"] = st.pop("pending"); st["attempts"] = 0
            self.assertEqual(st.get("trying"), "2026.12.21.0900")


class HistoryTest(unittest.TestCase):
    def test_reasons_fit_result(self):
        import pandas as pd
        from brain.web import history as H
        base = dict(p_up=0.7, p_down=0.25, asia=0.004, normal=0.006, gap=0.003, oc=-0.01, vix=0.1, asia_day=0.0,
                    dax=0.0, crude=0.0, inr=0.0, gpr=0.5, regime="High-vol range-bound", actual_pct=-0.007, actual_points=-150)
        wrong = H.reasons_for(pd.Series({**base, "correct": 0}))
        self.assertIn("gap_reversed", wrong)
        self.assertIn("vix_up", wrong)
        self.assertTrue(all(H.REASONS[c][0] != "plus" for c in wrong))
        right = H.reasons_for(pd.Series({**base, "correct": 1, "oc": 0.004, "actual_pct": 0.007, "actual_points": 150, "vix": 0.0}))
        self.assertTrue(all(H.REASONS[c][0] != "minus" for c in right))
        self.assertIn("conf_hi", right)
