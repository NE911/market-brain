"""Risk Agent: calibration, expected range (adaptive conformal) and abstention."""
from __future__ import annotations

import numpy as np


def log_loss_row(p: np.ndarray, y: int) -> float:
    return float(-np.log(np.clip(p[y], 1e-6, 1)))


class RiskAgent:
    name = "RiskAgent"
    role = "Calibrate probabilities, size the expected range, decide when to say 'uncertain'"

    def __init__(self, cfg):
        self.cfg = cfg
        self.T = 1.0                   # temperature
        self.q = 1.28                  # range multiplier, adapted online (ACI-style)
        self.history: list[tuple[np.ndarray, int]] = []

    # -- calibration ----------------------------------------------------------
    def record(self, raw_p: np.ndarray, y: int):
        self.history.append((raw_p, y))
        self.history = self.history[-self.cfg.calib_window:]

    def refit_temperature(self):
        if len(self.history) < 60:
            return
        P = np.array([h[0] for h in self.history]); y = np.array([h[1] for h in self.history])
        best, bestT = 1e9, 1.0
        for T in np.linspace(0.6, 3.0, 25):
            q = self._temper(P, T)
            ll = -np.log(np.clip(q[np.arange(len(y)), y], 1e-6, 1)).mean()
            if ll < best:
                best, bestT = ll, T
        self.T = bestT

    @staticmethod
    def _temper(P, T):
        L = np.log(np.clip(P, 1e-6, 1)) / T
        L -= L.max(-1, keepdims=True)
        E = np.exp(L)
        return E / E.sum(-1, keepdims=True)

    def calibrate(self, p: np.ndarray) -> np.ndarray:
        return self._temper(p[None], self.T)[0]

    # -- expected range ------------------------------------------------------
    def interval(self, mu: float, sigma: float, h: int) -> tuple[float, float]:
        half = self.q * sigma * np.sqrt(h)
        return mu - half, mu + half

    def update_interval(self, realised: float, lo: float, hi: float):
        miss = float(realised < lo or realised > hi)
        self.q *= np.exp(self.cfg.aci_gamma * (miss - self.cfg.interval_alpha) * 5)
        self.q = float(np.clip(self.q, 0.3, 5.0))

    # -- decision -------------------------------------------------------------
    def decide(self, p: np.ndarray, drift_alarm: bool) -> dict:
        edge = float(p[2] - p[0])
        ent = float(-(p * np.log(np.clip(p, 1e-9, 1))).sum() / np.log(3))
        confidence = float(np.clip(abs(edge) * (1 - 0.5 * ent) * 2, 0, 1))
        if drift_alarm:
            signal, why = "UNCERTAIN", "drift alarm: model behaviour has changed recently"
        elif abs(edge) < self.cfg.min_edge:
            signal, why = "UNCERTAIN", f"edge {edge:+.3f} below threshold {self.cfg.min_edge}"
        elif p[1] > max(p[0], p[2]):
            signal, why = "SIDEWAYS", "sideways is the most likely outcome"
        else:
            signal, why = ("BULLISH" if edge > 0 else "BEARISH"), f"edge {edge:+.3f}"
        return {"signal": signal, "edge": edge, "entropy": ent, "confidence": confidence, "reason": why}
