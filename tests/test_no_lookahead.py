"""Leakage tests. Run:  python -m unittest discover -s tests -v

If any of these fail, every backtest number is suspect.
"""
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain import Brain, BrainConfig  # noqa: E402
from brain.agents import LedgerAgent  # noqa: E402
from brain.data import load_market, make_synthetic, read_series_csv  # noqa: E402
from brain.features import build_features  # noqa: E402

TMP = Path(tempfile.mkdtemp())
make_synthetic(TMP / "data", start="2016-01-01", end="2020-06-30", seed=3)


def _cfg(**kw):
    c = BrainConfig(data_dir=str(TMP / "data"), ledger_path=str(TMP / "ledger.sqlite"),
                    min_train_rows=300, retrain_every=42, holdout_days=0, experts=["logistic", "gbm", "analog"])
    return replace(c, **kw)


class TestDates(unittest.TestCase):
    def test_iso_and_nse_formats(self):
        p = TMP / "d.csv"
        p.write_text("Date,Close\n2024-01-05,1\n2024-02-03,2\n")
        self.assertEqual(list(read_series_csv(p).index.month), [1, 2])     # ISO never day-first
        p.write_text("Date,Close\n05-Jan-2024,1\n03-02-2024,2\n")
        idx = read_series_csv(p).index
        self.assertEqual((idx[0].month, idx[1].month, idx[1].day), (1, 2, 3))  # NSE day-first


class TestFeatures(unittest.TestCase):
    def test_truncation_invariance(self):
        cfg = _cfg(feature_groups=BrainConfig().feature_groups + ["events", "structure"])
        m, _ = load_market(cfg)
        full, _ = build_features(m, cfg.feature_groups)
        cut = 700
        part, _ = build_features(m.iloc[:cut], cfg.feature_groups)
        a, b = full.iloc[:cut].to_numpy(), part.to_numpy()
        same = np.isclose(a, b, equal_nan=True, rtol=1e-9, atol=1e-12)
        bad = [full.columns[j] for j in np.where(~same.all(0))[0]]
        self.assertFalse(bad, f"features change when future rows are removed: {bad}")


class TestPipeline(unittest.TestCase):
    def test_future_changes_do_not_alter_past_predictions(self):
        cfg = _cfg()
        m, _ = load_market(cfg)
        cut = len(m) - 120
        m2 = m.copy()
        rng = np.random.default_rng(0)
        shock = np.exp(np.cumsum(rng.normal(0, 0.03, len(m) - cut)))
        for col in ("open", "high", "low", "close"):
            m2.iloc[cut:, m2.columns.get_loc(col)] *= shock
        m2.iloc[cut:, m2.columns.get_loc("vix")] *= 2.5
        r1 = Brain(cfg, market=m, verbose=False).run(mode="final", record=False)["results"]
        r2 = Brain(cfg, market=m2, verbose=False).run(mode="final", record=False)["results"]
        cut_date = m.index[cut - 1]
        for h in cfg.horizons:
            a = r1[h][r1[h]["date"] <= cut_date]
            b = r2[h][r2[h]["date"] <= cut_date]
            self.assertGreater(len(a), 100)
            pa, pb = np.stack(a["p"]), np.stack(b["p"])
            self.assertTrue(np.allclose(pa, pb), f"h={h}: past predictions changed after altering the future")
            # sanity: the altered future should change later predictions
        later = np.stack(r1[1][r1[1]["date"] > cut_date]["p"]) - np.stack(r2[1][r2[1]["date"] > cut_date]["p"])
        self.assertGreater(np.abs(later).max(), 1e-6)


class TestPreOpen(unittest.TestCase):
    def test_preopen_uses_only_overnight_data(self):
        """Pre-open: row t may see the US close dated t (02:30 IST, before India opens) but never t+1."""
        cfg = _cfg(prediction_time="pre_open")
        m, _ = load_market(cfg)
        spx = read_series_csv(Path(cfg.data_dir) / "sp500.csv")["close"]
        for t in m.index[300:310]:
            self.assertAlmostEqual(m.loc[t, "spx"], spx[spx.index <= t].iloc[-1])
        after, _ = load_market(_cfg())                 # after-close mode lags one more row
        self.assertTrue(np.allclose(after["spx"].iloc[301:311].to_numpy(), m["spx"].iloc[300:310].to_numpy()))

    def test_preopen_future_changes_do_not_alter_past(self):
        cfg = _cfg(prediction_time="pre_open", label_mode="binary", experts=["logistic", "analog"])
        m, _ = load_market(cfg)
        cut = len(m) - 80
        m2 = m.copy()
        m2.iloc[cut:, m2.columns.get_loc("close")] *= 1.3
        m2.iloc[cut:, m2.columns.get_loc("spx")] *= 0.7
        r1 = Brain(cfg, market=m, verbose=False).run(mode="final", record=False)["results"][1]
        r2 = Brain(cfg, market=m2, verbose=False).run(mode="final", record=False)["results"][1]
        d = m.index[cut - 2]
        self.assertTrue(np.allclose(np.stack(r1[r1["date"] <= d]["p"]), np.stack(r2[r2["date"] <= d]["p"])))


class TestLedger(unittest.TestCase):
    def test_hash_chain_detects_tampering(self):
        led = LedgerAgent(str(TMP / "chain.sqlite"))
        rid = led.start_run("t", {"a": 1}, [], False)
        for k in range(5):
            led.record_prediction(rid, f"2020-01-0{k + 1}", 1, {"p_up": 0.5 + k / 100})
        led.flush()
        self.assertTrue(led.verify()["predictions"]["ok"])
        led.db.execute("UPDATE predictions SET payload='{\"p_up\": 0.99}' WHERE id=3")
        led.db.commit()
        self.assertFalse(led.verify()["predictions"]["ok"])


if __name__ == "__main__":
    unittest.main()


class TestLab(unittest.TestCase):
    def test_point_labels_exact(self):
        from brain.features import build_labels
        close = pd.Series([100.0, 104.0, 109.0, 106.0, 106.5], index=pd.bdate_range("2024-01-01", periods=5))
        lab = build_labels(close, [1], 0.25, band_points=5)[1]["cls"].tolist()
        self.assertEqual(lab, [1, 2, 1, 1, -1])      # +4 within, +5 up, -3 within, +0.5 within, unknown

    def test_market_features_truncation_invariant(self):
        cfg = _cfg()
        m, _ = load_market(cfg)
        m = m.assign(bench=m["spx"].bfill())          # any second series works as a benchmark here
        full, _ = build_features(m, ["price", "market"])
        part, _ = build_features(m.iloc[:600], ["price", "market"])
        self.assertTrue(np.allclose(full.iloc[:600].to_numpy(), part.to_numpy(), equal_nan=True))
