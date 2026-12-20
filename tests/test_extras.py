"""Strong-call cut-offs must come from 2017-2022 only; news check must never crash offline."""
import unittest

import numpy as np
import pandas as pd

from brain.lab import calibrate as CAL
from brain.news import news_check


def fake_pred(seed=1, n=2400):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2017-01-02", periods=n)
    p_up = rng.uniform(0.3, 0.8, n); p_down = 1 - p_up - 0.03
    close = np.full(n, 20000.0)
    move = rng.normal(0, 150, n)
    return pd.DataFrame({"date": dates, "p_up": p_up, "p_down": p_down, "p_side": 0.03, "close": close,
                         "lo": np.log(1 - 0.012), "hi": np.log(1 + 0.012), "actual_points": move,
                         "actual_up": move > 0, "correct": (p_up >= p_down) == (move > 0)})


class TestCalibrate(unittest.TestCase):
    def test_cutoff_ignores_2023_on(self):
        a = fake_pred()
        b = a.copy()
        late = b["date"] > CAL.DEV_END
        b.loc[late, "actual_points"] *= -1          # scramble the check period completely
        b["actual_up"] = b["actual_points"] > 0; b["correct"] = (b["p_up"] >= b["p_down"]) == b["actual_up"]
        ca, cb = CAL.fit(a, 5, None), CAL.fit(b, 5, None)
        self.assertEqual([t.get("cutoff") for t in ca["strong"]], [t.get("cutoff") for t in cb["strong"]])
        self.assertEqual(ca["ranges"]["k90"], cb["ranges"]["k90"])
        self.assertEqual(ca["ladder"]["survival"], cb["ladder"]["survival"])

    def test_ladder_is_monotone(self):
        c = CAL.fit(fake_pred(), 5, None)
        ex = CAL.apply(c, p_up=0.6, p_down=0.37, close=20000, range80=(-300, 320), T_pts=5, unit="pts",
                       pct_mode=False, kind="index")
        ups = ex["ladder"]["up"]
        self.assertTrue(all(x >= y for x, y in zip(ups, ups[1:])))
        self.assertLessEqual(ex["range90"][0], ex["range80"][0])


class TestNews(unittest.TestCase):
    def test_offline_never_raises(self):
        def boom(url):
            raise OSError("offline")
        r = news_check("Nifty 50", "^NSEI", "index", fetch=boom)
        self.assertEqual(r["mood"], "unknown"); self.assertEqual(r["count"], 0)


if __name__ == "__main__":
    unittest.main()
