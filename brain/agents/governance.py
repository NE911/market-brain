"""Governance Agent: protects the integrity of the research process.

* Locks the final holdout - touching it is recorded permanently in the ledger.
* Counts every completed run as a trial (feeds the Deflated Sharpe Ratio).
* Promotes a challenger run over the champion only if it is significantly
  better out-of-sample (Diebold-Mariano on log loss) - never automatically
  on a single lucky backtest.
"""
from __future__ import annotations

import numpy as np

from ..evaluation import diebold_mariano


class GovernanceAgent:
    name = "GovernanceAgent"
    role = "Guard the holdout, count trials, approve or reject model promotions"

    def __init__(self, ledger):
        self.ledger = ledger

    def check_holdout(self, include_holdout: bool) -> list[str]:
        msgs = []
        touches = self.ledger.holdout_touches()
        if include_holdout:
            msgs.append(f"WARNING: final holdout unlocked. Previous holdout runs: {touches}. "
                        "Results after the first touch are no longer a clean test.")
        else:
            msgs.append(f"Holdout locked (previous holdout runs: {touches}).")
        return msgs

    def compare(self, champ_ll: np.ndarray, chall_ll: np.ndarray, horizon: int, alpha=0.05) -> dict:
        stat, p = diebold_mariano(chall_ll, champ_ll, horizon)
        promote = bool(stat == stat and stat < 0 and p < alpha)
        return {"dm_stat": stat, "p_value": p, "promote_challenger": promote,
                "verdict": "PROMOTE challenger" if promote else "KEEP champion (no significant improvement)"}
