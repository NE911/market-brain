"""Learning Agent: matures predictions, feeds outcomes back, watches for drift."""
from __future__ import annotations

import numpy as np


class PageHinkley:
    """Detects a sustained rise in a loss stream (model getting worse)."""

    def __init__(self, delta=0.005, lam=3.0, burn_in=40):
        self.delta, self.lam, self.burn = delta, lam, burn_in
        self.reset()

    def reset(self):
        self.n, self.mean, self.cum, self.min_cum = 0, 0.0, 0.0, 0.0

    def update(self, x: float) -> bool:
        self.n += 1
        self.mean += (x - self.mean) / self.n
        self.cum += x - self.mean - self.delta
        self.min_cum = min(self.min_cum, self.cum)
        return self.n > self.burn and (self.cum - self.min_cum) > self.lam


class CUSUM:
    """Two-sided CUSUM on standardised residuals of the return forecast."""

    def __init__(self, k=0.5, h=8.0):
        self.k, self.h = k, h
        self.pos = self.neg = 0.0

    def update(self, z: float) -> bool:
        self.pos = max(0.0, self.pos + z - self.k)
        self.neg = max(0.0, self.neg - z - self.k)
        hit = self.pos > self.h or self.neg > self.h
        if hit:
            self.pos = self.neg = 0.0
        return hit


class LearningAgent:
    name = "LearningAgent"
    role = "Compare matured predictions with outcomes, update weights, detect drift"

    def __init__(self, cfg, horizon: int = 1):
        # overlapping h-day outcomes are autocorrelated -> widen thresholds with the horizon
        self.ph = PageHinkley(cfg.ph_delta, cfg.ph_lambda * horizon)
        self.cusum = CUSUM(h=8.0 * horizon ** 0.5)
        self.alarm_until = -1
        self.events: list[tuple[int, str]] = []

    def observe(self, i: int, ens_loss: float, z_resid: float) -> bool:
        """Returns True when drift is detected at row i."""
        hit_ph = self.ph.update(ens_loss)
        hit_cu = self.cusum.update(float(np.clip(z_resid, -6, 6)))
        if hit_ph or hit_cu:
            self.events.append((i, "page-hinkley(log-loss)" if hit_ph else "cusum(return residual)"))
            self.ph.reset()
            self.alarm_until = i + 10
            return True
        return False

    def alarm(self, i: int) -> bool:
        return i <= self.alarm_until
