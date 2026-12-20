"""Ensemble Router (dynamic Mixture of Experts).

Weights come from exponentially-weighted out-of-sample log loss, tracked per
regime, and are shrunk towards equal weights until enough matured evidence
exists. Only *matured* predictions (outcome already known) update the weights.
A Governance rule quarantines experts that are worse than climatology.
"""
from __future__ import annotations

import numpy as np


class EnsembleRouter:
    name = "EnsembleRouter"
    role = "Select and weight specialist experts for current conditions"

    def __init__(self, experts: list[str], n_regimes: int, eta: float, decay: float,
                 shrink_evidence: int, quarantine_margin: float):
        self.experts = experts
        self.eta, self.decay, self.shrink, self.qm = eta, decay, shrink_evidence, quarantine_margin
        K, R = len(experts), n_regimes
        self.loss = np.zeros((R + 1, K))      # last row = regime-agnostic
        self.clim_loss = np.zeros(R + 1)
        self.count = np.zeros(R + 1)

    def update(self, regime_probs: np.ndarray, expert_losses: np.ndarray, clim_loss: float):
        """Called when a prediction matures. Soft-assign the loss to regimes."""
        w = np.r_[regime_probs, 1.0]
        self.loss = self.decay ** w[:, None] * self.loss + w[:, None] * expert_losses[None]
        self.clim_loss = self.decay ** w * self.clim_loss + w * clim_loss
        self.count = self.decay ** w * self.count + w

    def weights(self, regime_probs: np.ndarray) -> tuple[np.ndarray, list[str]]:
        K = len(self.experts)
        R = len(regime_probs)
        # regime-conditional evidence blended with global evidence
        L = regime_probs @ self.loss[:R] + 0.25 * self.loss[R]
        C = regime_probs @ self.count[:R] + 0.25 * self.count[R]
        CL = regime_probs @ self.clim_loss[:R] + 0.25 * self.clim_loss[R]
        if C < 1:
            return np.full(K, 1 / K), []
        avg = L / C
        hedge = np.exp(-self.eta * C ** 0.5 * (avg - avg.min()))
        hedge /= hedge.sum()
        lam = min(1.0, C / self.shrink)
        w = (1 - lam) * np.full(K, 1 / K) + lam * hedge
        quarantined = []
        if C >= self.shrink:
            bad = avg > CL / C + self.qm
            if bad.all():
                bad[np.argmin(avg)] = False
            w[bad] = 0
            quarantined = [e for e, b in zip(self.experts, bad) if b]
        return w / w.sum(), quarantined
