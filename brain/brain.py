"""The Brain: orchestrates the specialist agents through the point-in-time cycle.

For every trading day t (after the close) and every horizon h it:
  1. Learns from predictions whose horizon has just expired (LearningAgent)
  2. Retrains experts on schedule or when drift is detected (purged + embargoed)
  3. Reads the current regime with a filtered HMM (RegimeAgent)
  4. Collects forecasts from specialist experts
  5. Weights them dynamically (EnsembleRouter / Mixture of Experts)
  6. Calibrates, sizes the expected range, and decides whether to abstain (RiskAgent)
  7. Writes the prediction to the hash-chained ledger BEFORE the outcome exists
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .agents import (REGISTRY, EnsembleRouter, GovernanceAgent, LearningAgent, LedgerAgent,
                     RegimeAgent, RiskAgent, climatology, log_loss_row, persistence)
from .config import BrainConfig
from .data import load_market
from .features import build_features, build_labels, regime_inputs

REGIME_REFIT_EVERY = 63


@dataclass
class HorizonMind:
    h: int
    experts: dict
    router: EnsembleRouter
    risk: RiskAgent
    learning: LearningAgent
    clim: np.ndarray = field(default_factory=lambda: np.full(3, 1 / 3))
    class_mz: np.ndarray = field(default_factory=lambda: np.array([-1.0, 0.0, 1.0]))
    last_retrain: int = -10 ** 9
    train_rows: np.ndarray | None = None
    cache: dict = field(default_factory=dict)       # row -> {expert: probs}
    pending: dict = field(default_factory=dict)     # row -> info needed at maturity
    retrains: list = field(default_factory=list)


class Brain:
    def __init__(self, cfg: BrainConfig, market: pd.DataFrame | None = None, verbose: bool = True):
        self.cfg, self.verbose = cfg, verbose
        if market is None:
            market, notes = load_market(cfg)
        else:
            notes = ["market frame supplied directly"]
        self.market, self.data_notes = market, notes
        self.X, self.groups = build_features(market, cfg.feature_groups, cfg.prediction_time)
        self.feature_names = list(self.X.columns)
        self.labels = build_labels(market["close"], cfg.horizons, cfg.sideways_k, cfg.label_mode, market["open"],
                                   getattr(cfg, "band_points", None), getattr(cfg, "band_pct", None))
        self.Z = regime_inputs(market["close"])
        self.trend = market["close"] / market["close"].rolling(100, min_periods=50).mean() - 1
        self.dates = market.index

    def log(self, *a):
        if self.verbose:
            print(*a, flush=True)

    # ------------------------------------------------------------------ helpers
    def _new_mind(self, h: int) -> HorizonMind:
        c = self.cfg
        return HorizonMind(
            h=h,
            experts={e: REGISTRY[e](seed=c.seed) for e in c.experts},
            router=EnsembleRouter(c.experts + ["base_rate"], c.n_regimes, c.hedge_eta, c.hedge_decay, c.shrink_evidence,
                                  c.quarantine_margin),
            risk=RiskAgent(c), learning=LearningAgent(c, h))

    def _retrain(self, m: HorizonMind, i: int, end: int, reason: str):
        c, h = self.cfg, m.h
        lab = self.labels[h]
        last = i - h - c.embargo_days                       # purge: label must be known at t
        first = c.warmup_rows if c.window == "expanding" else max(c.warmup_rows, last - c.rolling_rows)
        rows = np.arange(first, last + 1)
        rows = rows[lab["cls"].to_numpy()[rows] >= 0]
        Xtr = self.X.iloc[rows].to_numpy()
        ytr = lab["cls"].to_numpy()[rows].astype(int)
        for e in m.experts.values():
            e.fit(Xtr, ytr)
        m.clim = climatology(ytr, 1)[0]
        z = (lab["ret"] / (lab["sigma"] * np.sqrt(h))).to_numpy()[rows]
        m.class_mz = np.array([np.nanmean(z[ytr == k]) if (ytr == k).any() else 0.0 for k in range(3)])
        m.train_rows = rows
        m.last_retrain = i
        m.risk.refit_temperature()
        block = np.arange(i, min(i + c.retrain_every, end))
        Xb = self.X.iloc[block].to_numpy()
        probs = {name: e.predict_proba(Xb) for name, e in m.experts.items()}
        probs["base_rate"] = np.tile(m.clim, (len(block), 1))   # the 'I don't know' expert
        m.cache = {r: {name: probs[name][k] for name in probs} for k, r in enumerate(block)}
        m.retrains.append((self.dates[i].date().isoformat(), reason, int(len(rows))))

    # --------------------------------------------------------------------- run
    def run(self, label="walk-forward", mode="research", record=True) -> dict:
        """mode: research (holdout locked) | final (holdout evaluated, logged) | live."""
        c = self.cfg
        n = len(self.market)
        end = n if mode in ("final", "live") else n - c.holdout_days
        start = c.warmup_rows + c.min_train_rows + max(c.horizons) + c.embargo_days
        if end - start < 50:
            raise ValueError(f"Not enough data: {n} rows; need > {start + 50 + (0 if mode != 'research' else c.holdout_days)}")
        ledger = LedgerAgent(c.ledger_path) if record else None
        gov = GovernanceAgent(ledger) if ledger else None
        gov_msgs = gov.check_holdout(mode == "final") if gov else []
        for msg in gov_msgs:
            self.log("[Governance]", msg)
        run_id = ledger.start_run(label, c.to_dict(), self.data_notes, {"research": 0, "final": 1, "live": 2}[mode]) if ledger else "dry"
        self.log(f"[Brain] run {run_id}: predicting {self.dates[start].date()} -> {self.dates[end - 1].date()} "
                 f"({end - start} days, horizons {c.horizons})")

        regime = RegimeAgent(c)
        minds = {h: self._new_mind(h) for h in c.horizons}
        rows_out = {h: [] for h in c.horizons}
        R = None
        t0 = time.time()
        cls_arr = {h: self.labels[h]["cls"].to_numpy() for h in c.horizons}
        ret_arr = {h: self.labels[h]["ret"].to_numpy() for h in c.horizons}
        sig_arr = self.labels[c.horizons[0]]["sigma"].to_numpy()

        for i in range(start, end):
            date = self.dates[i]
            # --- regime (refit on data <= t, filtered probabilities only)
            if R is None or (i - start) % REGIME_REFIT_EVERY == 0:
                regime.fit(self.Z, i + 1)
                R = regime.filtered(self.Z, end).to_numpy()
            rp = R[i]
            if np.isnan(rp).any():
                rp = np.full(c.n_regimes, 1 / c.n_regimes)
            reg_label = RegimeAgent.describe(rp, float(self.trend.iloc[i]) if pd.notna(self.trend.iloc[i]) else 0.0)

            for h, m in minds.items():
                # 1. LEARN from the prediction made h days ago (its outcome is now known)
                j = i - h
                if j in m.pending:
                    info = m.pending.pop(j)
                    y, ret = int(cls_arr[h][j]), float(ret_arr[h][j])
                    e_losses = np.array([log_loss_row(info["experts"][e], y) for e in m.router.experts])
                    m.router.update(info["rp"], e_losses, log_loss_row(info["clim"], y))
                    m.risk.record(info["raw"], y)
                    m.risk.update_interval(ret, info["lo"], info["hi"])
                    z = (ret - info["mu"]) / (info["sigma"] * np.sqrt(h) + 1e-12)
                    drift = m.learning.observe(i, log_loss_row(info["p"], y), z)
                    if ledger:
                        ledger.record_outcome(run_id, self.dates[j].date().isoformat(), h,
                                              {"class": y, "return": round(ret, 6), "realised_on": date.date().isoformat(),
                                               "log_loss": round(log_loss_row(info["p"], y), 4),
                                               "in_range": bool(info["lo"] <= ret <= info["hi"]), "drift_detected": drift})
                    if drift and i - m.last_retrain >= 10:
                        self._retrain(m, i, end, "drift")
                # 2. RETRAIN on schedule
                if i - m.last_retrain >= c.retrain_every or i not in m.cache:
                    self._retrain(m, i, end, "initial" if m.last_retrain < 0 else "scheduled")
                # 3-5. EXPERTS + ROUTER
                ep = m.cache[i]
                w, quarantined = m.router.weights(rp)
                raw = sum(wk * ep[e] for wk, e in zip(w, m.router.experts))
                raw = raw / raw.sum()
                # 6. RISK
                p = m.risk.calibrate(raw)
                sigma = float(sig_arr[i]) if np.isfinite(sig_arr[i]) else 0.01
                mu = float(sigma * np.sqrt(h) * (p @ m.class_mz))
                lo, hi = m.risk.interval(mu, sigma, h)
                alarm = m.learning.alarm(i)
                dec = m.risk.decide(p, alarm)
                persist_cls = cls_arr[h][i - h] if i - h >= 0 else -1
                p_persist = persistence(np.array([persist_cls]), m.clim[None])[0]
                m.pending[i] = {"experts": ep, "rp": rp, "clim": m.clim.copy(), "raw": raw, "p": p,
                                "mu": mu, "sigma": sigma, "lo": lo, "hi": hi}
                y_now = int(cls_arr[h][i]) if i + h < end else -1
                row = {"date": date, "horizon": h, "p": p, "p_raw": raw, "p_clim": m.clim.copy(), "p_persist": p_persist,
                       "y": y_now, "ret": float(ret_arr[h][i]) if i + h < end else np.nan,
                       "ret_oc": float(self.labels[h]["ret_oc"].iloc[i]) if (h == 1 and i + h < end and "ret_oc" in self.labels[h]) else np.nan,
                       "sigma": sigma, "mu": mu, "lo": lo, "hi": hi, "regime": int(np.argmax(rp)),
                       "regime_label": reg_label, "signal": dec["signal"], "confidence": dec["confidence"],
                       "drift_alarm": alarm, "temperature": m.risk.T, "range_q": m.risk.q}
                for e, wk in zip(m.router.experts, w):
                    row[f"p_{e}"] = ep[e]
                    row[f"w_{e}"] = float(wk)
                rows_out[h].append(row)
                # 7. LEDGER (written before the outcome exists)
                if ledger:
                    ledger.record_prediction(run_id, date.date().isoformat(), h,
                                             self._payload(m, i, p, raw, ep, w, quarantined, rp, reg_label, dec, mu, lo, hi, sigma))
            if self.verbose and (i - start) % 250 == 0:
                self.log(f"  {date.date()}  regime={reg_label:<32} elapsed {time.time() - t0:5.1f}s")

        results = {h: pd.DataFrame(rows_out[h]) for h in c.horizons}
        meta = {"run_id": run_id, "mode": mode, "start": self.dates[start], "end": self.dates[end - 1],
                "retrains": {h: m.retrains for h, m in minds.items()},
                "drift_events": {h: [(self.dates[k].date().isoformat(), why) for k, why in m.learning.events] for h, m in minds.items()},
                "governance": gov_msgs, "data_notes": self.data_notes,
                "n_trials": (ledger.n_trials() + 1) if ledger else 1}
        self._ledger, self._meta = ledger, meta
        return {"results": results, "meta": meta}

    def _payload(self, m, i, p, raw, ep, w, quarantined, rp, reg_label, dec, mu, lo, hi, sigma):
        c = self.cfg
        trace = [
            f"DataAgent: features from {self.dates[0].date()} to {self.dates[i].date()} only; "
            f"{int(self.X.iloc[i].notna().sum())}/{len(self.feature_names)} features available",
            f"RegimeAgent: {reg_label} (filtered probs {np.round(rp, 2).tolist()})",
            "Experts: " + ", ".join(f"{e} up={ep[e][2]:.2f}/down={ep[e][0]:.2f}" for e in c.experts),
            "EnsembleRouter: weights " + ", ".join(f"{e}={wk:.2f}" for e, wk in zip(m.router.experts, w))
            + (f"; quarantined {quarantined}" if quarantined else ""),
            f"RiskAgent: temperature {m.risk.T:.2f}, {int(100 * (1 - c.interval_alpha))}% range "
            f"[{lo:+.2%}, {hi:+.2%}] -> {dec['signal']} ({dec['reason']})",
        ]
        factors = []
        if "logistic" in m.experts:
            factors = m.experts["logistic"].attribution(self.X.iloc[[i]].to_numpy(), self.feature_names)
        analogs = []
        if "analog" in m.experts and m.h == c.horizons[0]:
            pipe = m.experts["analog"].model
            zrow = pipe[:-1].transform(self.X.iloc[[i]].to_numpy())
            _, idx = pipe[-1].kneighbors(zrow, n_neighbors=5)
            lab = self.labels[m.h]
            for k in idx[0]:
                r = int(m.train_rows[k])
                analogs.append({"date": self.dates[r].date().isoformat(),
                                "next_return": round(float(lab["ret"].iloc[r]), 5)})
        return {"p_down": round(float(p[0]), 4), "p_side": round(float(p[1]), 4), "p_up": round(float(p[2]), 4),
                "raw": np.round(raw, 4).tolist(), "experts": {e: np.round(ep[e], 4).tolist() for e in c.experts},
                "weights": {e: round(float(wk), 4) for e, wk in zip(m.router.experts, w)}, "quarantined": quarantined,
                "regime": reg_label, "regime_probs": np.round(rp, 3).tolist(), "signal": dec["signal"],
                "confidence": round(dec["confidence"], 3), "reason": dec["reason"], "expected_return": round(mu, 6),
                "range": [round(lo, 6), round(hi, 6)], "volatility_daily": round(sigma, 6),
                "top_factors": [(f, round(v, 3)) for f, v in factors], "analogs": analogs,
                "close": float(self.market["close"].iloc[i]), "trace": trace}

    def finish(self, summary: dict):
        if self._ledger:
            self._ledger.finish_run(self._meta["run_id"], summary)
