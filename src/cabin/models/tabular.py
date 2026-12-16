"""Tabular baselines: ridge regression and gradient-boosted trees (LightGBM).

Inputs are bond, line and market features, and optionally the hand-built basket features of
:mod:`cabin.plant.features`: everything a practitioner could compute from observed data,
including side-netted shares. Hyperparameters are chosen on the validation split.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from cabin.data import Featurizer, ObservedWorld
from cabin.plant.features import basket_features

RIDGE_ALPHAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
GBM_PARAMS = {
    "objective": "regression",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_data_in_leaf": 20,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "feature_fraction": 0.8,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 8,
    "verbose": -1,
}
GBM_ROUNDS, GBM_PATIENCE = 5000, 200


class TabularPredictor:
    def __init__(self, name: str, kind: str, basket: bool, seed: int = 0) -> None:
        if kind not in ("ridge", "gbm"):
            raise ValueError(f"unknown tabular model {kind!r}")
        self.name, self.kind, self.basket, self.seed = name, kind, basket, seed

    def fit(self, obs: ObservedWorld) -> TabularPredictor:
        self.features = Featurizer(obs)
        self.bonds = obs.bonds
        train, val = obs.lines("train"), obs.lines("val")
        x, y = self._x(train), train["y"].to_numpy()
        xv, yv = self._x(val), val["y"].to_numpy()
        if self.kind == "ridge":
            self.model = _Ridge.select(x, y, xv, yv)
        else:
            train_set = lgb.Dataset(x, y)
            self.model = lgb.train(
                {**GBM_PARAMS, "seed": self.seed},
                train_set,
                num_boost_round=GBM_ROUNDS,
                valid_sets=[lgb.Dataset(xv, yv, reference=train_set)],
                callbacks=[lgb.early_stopping(GBM_PATIENCE, verbose=False)],
            )
        return self

    def predict(self, lines: pd.DataFrame) -> np.ndarray:
        if self.kind == "ridge":
            return self.model.predict(self._x(lines))
        x = self._x(lines)
        return np.asarray(self.model.predict(x, num_iteration=self.model.best_iteration))

    def describe(self) -> dict[str, object]:
        if self.kind == "ridge":
            return {"alpha": self.model.alpha}
        return {"trees": int(self.model.best_iteration)}

    def _x(self, lines: pd.DataFrame) -> np.ndarray:
        x = self.features.tabular(lines)
        if self.basket:
            x = np.c_[x, basket_features(lines, self.bonds).to_numpy()]
        return x


class _Ridge:
    """Ridge on standardised features with an unpenalised intercept."""

    def __init__(self, x: np.ndarray, y: np.ndarray, alpha: float) -> None:
        self.alpha = alpha
        self.mu, sd = x.mean(axis=0), x.std(axis=0)
        self.sd = np.where(sd > 0, sd, 1.0)
        z = (x - self.mu) / self.sd
        self.intercept = y.mean()
        gram = z.T @ z + alpha * len(z) * np.eye(z.shape[1])
        self.coef = np.linalg.solve(gram, z.T @ (y - self.intercept))

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.intercept + ((x - self.mu) / self.sd) @ self.coef

    @classmethod
    def select(cls, x: np.ndarray, y: np.ndarray, xv: np.ndarray, yv: np.ndarray) -> _Ridge:
        fits = [cls(x, y, a) for a in RIDGE_ALPHAS]
        errors = [np.mean((f.predict(xv) - yv) ** 2) for f in fits]
        return fits[int(np.argmin(errors))]
