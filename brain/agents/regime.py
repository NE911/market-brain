"""Regime Agent: Gaussian HMM fitted on past data, read with FILTERED probabilities.

Smoothed (forward-backward / Viterbi) state estimates use future observations
and would leak. This agent only ever uses the forward filter.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class GaussianHMM:
    def __init__(self, n_states=3, n_iter=30, seed=0):
        self.k, self.n_iter, self.rng = n_states, n_iter, np.random.default_rng(seed)

    def _logb(self, X):
        var = self.var[None, :, :]
        return -0.5 * (np.log(2 * np.pi * var) + (X[:, None, :] - self.mu[None]) ** 2 / var).sum(-1)

    def _b(self, X):
        lb = self._logb(X)
        m = lb.max(1, keepdims=True)
        return np.exp(lb - m)

    def _forward(self, B, A, pi):
        T, k = B.shape
        a = np.empty((T, k)); c = np.empty(T)
        x = pi * B[0]; c[0] = x.sum(); a[0] = x / c[0]
        for t in range(1, T):
            x = (a[t - 1] @ A) * B[t]
            c[t] = x.sum(); a[t] = x / c[t]
        return a, c

    def fit(self, X: np.ndarray, warm: "GaussianHMM | None" = None):
        T, d = X.shape
        k = self.k
        if warm is not None:
            self.mu, self.var, self.logA, self.logpi = warm.mu.copy(), warm.var.copy(), warm.logA.copy(), warm.logpi.copy()
        else:
            q = np.quantile(X[:, -1], np.linspace(0.15, 0.85, k))          # spread by volatility
            order = np.argsort(np.abs(X[:, -1][:, None] - q[None]), axis=1)[:, 0]
            self.mu = np.stack([X[order == j].mean(0) if (order == j).sum() > 5 else X.mean(0) for j in range(k)])
            self.var = np.tile(X.var(0) + 1e-6, (k, 1))
            A = np.full((k, k), 0.05 / (k - 1)); np.fill_diagonal(A, 0.95)
            self.logA, self.logpi = np.log(A), np.log(np.full(k, 1 / k))
        for _ in range(self.n_iter):
            A, pi = np.exp(self.logA), np.exp(self.logpi)
            B = self._b(X)
            a, c = self._forward(B, A, pi)
            b = np.empty((T, k)); b[-1] = 1
            for t in range(T - 2, -1, -1):
                b[t] = (A @ (B[t + 1] * b[t + 1])) / c[t + 1]
            g = a * b
            g /= g.sum(1, keepdims=True)
            xi = (a[:-1, :, None] * A[None] * (B[1:] * b[1:])[:, None, :]) / c[1:, None, None]
            A = xi.sum(0) + 1e-3
            self.logA = np.log(A / A.sum(1, keepdims=True))
            self.logpi = np.log(g[0] + 1e-6) - np.log((g[0] + 1e-6).sum())
            w = g.sum(0) + 1e-9
            self.mu = (g.T @ X) / w[:, None]
            self.var = (g.T @ X ** 2) / w[:, None] - self.mu ** 2 + 1e-6
        # canonical ordering: state 0 = lowest volatility (last column = log vol)
        order = np.argsort(self.mu[:, -1])
        self.mu, self.var = self.mu[order], self.var[order]
        self.logA, self.logpi = self.logA[np.ix_(order, order)], self.logpi[order]
        return self

    def filter(self, X: np.ndarray) -> np.ndarray:
        """P(state_t | x_1..x_t) for every t - forward pass only."""
        a, _ = self._forward(self._b(X), np.exp(self.logA), np.exp(self.logpi))
        return a


VOL_NAMES = {3: ["Low-vol", "Normal-vol", "High-vol"], 2: ["Low-vol", "High-vol"]}


class RegimeAgent:
    name = "RegimeAgent"
    role = "Identify what kind of market we are in (filtered HMM + trend)"

    def __init__(self, cfg):
        self.cfg, self.hmm = cfg, None

    def fit(self, Z: pd.DataFrame, train_end: int):
        X = Z.iloc[:train_end].dropna().to_numpy()
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-9
        self.hmm = GaussianHMM(self.cfg.n_regimes, self.cfg.hmm_iters, self.cfg.seed).fit(
            (X - self.mu_) / self.sd_, warm=self.hmm)

    def filtered(self, Z: pd.DataFrame, upto: int) -> pd.DataFrame:
        """Filtered regime probabilities for rows [0, upto) using params from the last fit."""
        sub = Z.iloc[:upto]
        valid = sub.dropna()
        P = self.hmm.filter(((valid.to_numpy() - self.mu_) / self.sd_))
        return pd.DataFrame(P, index=valid.index).reindex(sub.index)

    @staticmethod
    def describe(probs: np.ndarray, trend: float) -> str:
        names = VOL_NAMES.get(len(probs), [f"S{i}" for i in range(len(probs))])
        s = int(np.argmax(probs))
        direction = "uptrend" if trend > 0.01 else "downtrend" if trend < -0.01 else "range-bound"
        label = f"{names[s]} {direction}"
        if s == len(probs) - 1 and trend < -0.05:
            label = "Crisis / high-vol downtrend"
        if probs.max() < 0.6:
            label += " (transition)"
        return label
