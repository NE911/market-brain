"""Specialist expert agents. Each outputs P(down), P(sideways), P(up).

LightGBM is used when installed; otherwise sklearn's HistGradientBoosting
(same algorithm family) so the app runs with no extra installs.
"""
from __future__ import annotations

import os

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:  # optional
    import lightgbm as lgb  # type: ignore
except Exception:  # pragma: no cover
    lgb = None

CLASSES = np.array([0, 1, 2])


def _full_proba(model, X, classes_seen):
    """Expand predict_proba to all three classes (a class may be absent in training)."""
    p = model.predict_proba(X)
    out = np.full((len(X), 3), 1e-4)
    for j, c in enumerate(classes_seen):
        out[:, int(c)] = p[:, j]
    return out / out.sum(1, keepdims=True)


class Expert:
    name = "expert"
    role = ""

    def __init__(self, seed=0):
        self.seed, self.model = seed, None

    def build(self):
        raise NotImplementedError

    def fit(self, X, y, w=None):
        self.model = self.build()
        kw = {}
        if w is not None:
            last = self.model.steps[-1][0] if hasattr(self.model, "steps") else None
            kw = {f"{last}__sample_weight": w} if last else {"sample_weight": w}
        try:
            self.model.fit(X, y, **kw)
        except TypeError:
            self.model.fit(X, y)
        self.classes_ = self.model.classes_
        return self

    def predict_proba(self, X):
        return _full_proba(self.model, X, self.classes_)


class LogisticExpert(Expert):
    name, role = "logistic", "Regularised linear baseline; also provides factor attribution"

    def build(self):
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=0.01, max_iter=2000))

    def attribution(self, X_row, feature_names, top=6):
        """Linear contribution of each feature to log-odds(up) - log-odds(down)."""
        imp, sc, lr = (self.model.named_steps[k] for k in ("simpleimputer", "standardscaler", "logisticregression"))
        z = sc.transform(imp.transform(X_row))[0]
        cls = list(lr.classes_)
        if 0 not in cls or 2 not in cls:
            return []
        if len(cls) == 2:            # binary model: coef_ is already log-odds(up) vs down
            coef = lr.coef_[0]
        else:
            coef = lr.coef_[cls.index(2)] - lr.coef_[cls.index(0)]
        contrib = coef * z
        idx = np.argsort(-np.abs(contrib))[:top]
        return [(feature_names[i], float(contrib[i])) for i in idx]


class GBMExpert(Expert):
    name, role = "gbm", "Gradient boosting: nonlinear factor interactions"

    def build(self):
        if lgb is not None:
            return lgb.LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=8, max_depth=3,
                                      min_child_samples=80, subsample=0.8, subsample_freq=1,
                                      colsample_bytree=0.7, reg_lambda=5.0, random_state=self.seed,
                                      verbose=-1)
        return HistGradientBoostingClassifier(max_iter=120, learning_rate=0.03, max_depth=3, max_leaf_nodes=8,
                                              min_samples_leaf=80, l2_regularization=10.0,
                                              random_state=self.seed)


class ForestExpert(Expert):
    name, role = "forest", "Random forest: robust pattern classification"

    def build(self):
        return make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestClassifier(n_estimators=150, max_depth=6, min_samples_leaf=25,
                                                    max_features=0.4, n_jobs=1 if os.environ.get("MB_SINGLE_PROCESS") else -1,
                                                    random_state=self.seed))


class AnalogExpert(Expert):
    name, role = "analog", "Historical analogue search: what happened after similar conditions"

    def build(self):
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             KNeighborsClassifier(n_neighbors=75, weights="distance"))

    def fit(self, X, y, w=None):  # KNN has no sample weights
        return super().fit(X, y, None)


REGISTRY = {"logistic": LogisticExpert, "gbm": GBMExpert, "forest": ForestExpert, "analog": AnalogExpert}


# ---- benchmarks (never part of the ensemble; used to judge it) ---------------

def climatology(y_train: np.ndarray, n: int) -> np.ndarray:
    f = np.bincount(y_train, minlength=3).astype(float) + 1
    return np.tile(f / f.sum(), (n, 1))


def persistence(last_cls: np.ndarray, clim: np.ndarray, strength=0.15) -> np.ndarray:
    """Tilts climatology towards repeating the previous move."""
    p = clim.copy()
    for i, c in enumerate(last_cls):
        if c in (0, 1, 2):
            p[i] = (1 - strength) * p[i]
            p[i, int(c)] += strength
    return p
