"""Central configuration for the Market Brain.

Every knob that affects results lives here so that each run can be logged
to the ledger as an experiment (needed for multiple-testing corrections).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class SeriesSpec:
    """How an input series becomes available relative to the prediction time.

    Predictions are made after the Indian close on day t (default 20:00 IST).
    ``lag_days`` = number of trading rows the value must be shifted so that the
    value used at row t was genuinely published before the prediction time.
    """
    name: str
    file: str
    lag_days: int = 0
    required: bool = False


@dataclass
class BrainConfig:
    # --- data -------------------------------------------------------------
    data_dir: str = "data"
    index_file: str = "nifty50.csv"          # date, open, high, low, close[, volume]
    extra_series: list[SeriesSpec] = field(default_factory=lambda: [
        SeriesSpec("vix", "india_vix.csv", lag_days=0),
        SeriesSpec("spx", "sp500.csv", lag_days=1),      # US closes after India
        SeriesSpec("us10y", "us10y.csv", lag_days=1),
        SeriesSpec("crude", "crude.csv", lag_days=1),
        SeriesSpec("usdinr", "usdinr.csv", lag_days=0),
        SeriesSpec("dxy", "dxy.csv", lag_days=1),
        SeriesSpec("fii_dii", "fii_dii.csv", lag_days=1),  # conservative: published late evening
    ])

    # --- labels -------------------------------------------------------------
    horizons: list[int] = field(default_factory=lambda: [1, 5])
    sideways_k: float = 0.25          # |ret| < k * sigma_t * sqrt(h)  -> sideways
    label_mode: str = "three_class"   # or "binary": up vs down only (no sideways class)
    # Fixed move threshold instead of the volatility-scaled band (Prediction Lab):
    #   band_points=5  -> classes: up >= +5 points / down <= -5 points / within +-5 points
    #   band_pct=0.02  -> classes: up >= +2% / down <= -2% / within +-2%
    band_points: float | None = None
    band_pct: float | None = None
    # when the forecast is made:
    #   after_close: after the Indian close on day t (US session of day t NOT yet known)
    #   pre_open:    ~08:45 IST on day t+1 (US close, yields, crude, DXY of day t known;
    #                today's Indian open is NOT known)
    prediction_time: str = "after_close"

    # --- walk-forward -------------------------------------------------------
    warmup_rows: int = 260            # rows needed before features are valid
    min_train_rows: int = 750         # ~3 years initial learning (2016-2018)
    retrain_every: int = 21           # trading days between scheduled retrains
    embargo_days: int = 2             # extra gap after purging
    window: str = "expanding"         # or "rolling"
    rolling_rows: int = 1500
    holdout_days: int = 250           # locked final holdout (approx. 12 months)

    # --- features -----------------------------------------------------------
    # optional extra group: "structure" (era flags for SEBI/NSE rule changes; test with `ablate`)
    feature_groups: list[str] = field(default_factory=lambda: [
        "technical", "volatility", "derivatives", "global", "flows", "psychology", "calendar"])

    # --- experts / ensemble -------------------------------------------------
    experts: list[str] = field(default_factory=lambda: ["logistic", "gbm", "forest", "analog"])
    hedge_eta: float = 2.0            # learning rate of exponential weights
    hedge_decay: float = 0.97         # forgetting factor for losses
    shrink_evidence: int = 60         # matured predictions before trusting hedge weights fully
    quarantine_margin: float = 0.02   # expert removed if worse than climatology by this (log-loss)

    # --- regime -------------------------------------------------------------
    n_regimes: int = 3
    hmm_iters: int = 30

    # --- risk / uncertainty ------------------------------------------------
    interval_alpha: float = 0.20      # 80% expected range
    aci_gamma: float = 0.02
    min_edge: float = 0.08            # |P(up) - P(down)| required to emit a signal
    calib_window: int = 250

    # --- drift --------------------------------------------------------------
    ph_delta: float = 0.005
    ph_lambda: float = 3.0

    # --- evaluation ---------------------------------------------------------
    cost_bps: float = 5.0             # per unit change in position (fees+slippage)

    # --- ledger -------------------------------------------------------------
    ledger_path: str = "ledger/brain_ledger.sqlite"
    seed: int = 7

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def load(cls, path: str | None) -> "BrainConfig":
        if not path:
            return cls()
        raw = json.loads(Path(path).read_text())
        cfg = cls()
        for k, v in raw.items():
            if k == "extra_series":
                v = [SeriesSpec(**s) for s in v]
            if not hasattr(cfg, k):
                raise KeyError(f"Unknown config key: {k}")
            setattr(cfg, k, v)
        return cfg
