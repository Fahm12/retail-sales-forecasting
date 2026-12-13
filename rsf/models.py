"""Baselines and the learned model, all producing the same forecast matrix.

A forecast is an array of shape (horizon, n_skus): the expected units sold for
each SKU on each of the next ``horizon`` days.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from .features import MAX_HORIZON, Panel, Profile, origin_features, training_rows

GBM_PARAMS = dict(
    loss="squared_error",
    max_iter=400,
    learning_rate=0.05,
    max_leaf_nodes=31,
    min_samples_leaf=20,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=0,
)
RIDGE_ALPHA = 3.0


def naive_last(values: np.ndarray, t_end: int, horizon: int) -> np.ndarray:
    """Repeat the last observed day for every horizon step."""
    return np.repeat(values[:, t_end - 1:t_end], horizon, axis=1).T


def moving_average(values: np.ndarray, t_end: int, horizon: int, window: int = 7) -> np.ndarray:
    """Repeat the mean of the last ``window`` days."""
    m = values[:, max(0, t_end - window):t_end].mean(axis=1)
    return np.repeat(m[None, :], horizon, axis=0)


def _season_index(index: int, origin: int, period: int) -> int:
    """Map a day index onto the history by stepping back whole seasons.

    ``origin`` is the first day the forecast must not read (usually the end of
    the training data). A target at or past it falls back to the same weekday
    one or more weeks earlier, so forecasting past the last export day works.
    """
    while index >= origin:
        index -= period
    return index


def seasonal_naive(values: np.ndarray, t_end: int, horizon: int, period: int = 7) -> np.ndarray:
    """Use the value from one season (a week) earlier, per horizon step."""
    idx = [max(_season_index(t_end - period + h, t_end, period), 0) for h in range(horizon)]
    return np.vstack([values[:, i] for i in idx])


def seasonal_mean(values: np.ndarray, t_end: int, horizon: int,
                  period: int = 7, weeks: int = 4) -> np.ndarray:
    """Average the same weekday over the last ``weeks`` weeks, per horizon step."""
    out = []
    for h in range(horizon):
        # Same weekday, one to ``weeks`` weeks before the target day.
        idx = []
        for w in range(1, weeks + 1):
            i = _season_index(t_end - period * w + h, t_end, period)
            if i >= 0:
                idx.append(i)
        if not idx:
            idx = [max(0, min(t_end, values.shape[1]) - 1)]
        out.append(values[:, idx].mean(axis=1))
    return np.vstack(out)


BASELINES = {
    "naive_last": lambda v, t, h: naive_last(v, t, h),
    "ma7": lambda v, t, h: moving_average(v, t, h, 7),
    "seasonal_naive": lambda v, t, h: seasonal_naive(v, t, h, 7),
    "seasonal_mean4w": lambda v, t, h: seasonal_mean(v, t, h, 7, 4),
}


class DirectForecaster:
    """Direct multi-horizon regression on origin features, pooled across SKUs.

    ``kind`` selects the learner: ``gbm`` (gradient-boosted trees),
    ``ridge`` (linear, on the same features) or ``ensemble`` (the mean of the
    two in log space). Targets are ``log1p(units)`` so errors are relative to
    each SKU's own level, which is what a unit-weighted WAPE cares about.
    """

    def __init__(self, kind: str = "ensemble", gbm_params: dict | None = None,
                 ridge_alpha: float = RIDGE_ALPHA):
        if kind not in {"gbm", "ridge", "ensemble"}:
            raise ValueError(f"unknown kind {kind!r}")
        self.kind = kind
        self.gbm_params = {**GBM_PARAMS, **(gbm_params or {})}
        self.ridge_alpha = ridge_alpha

    def fit(self, panel: Panel, t_end: int, max_horizon: int = MAX_HORIZON) -> "DirectForecaster":
        X, y = training_rows(panel, t_end, max_horizon=max_horizon)
        target = np.log1p(y)
        self.models_ = []
        if self.kind in {"gbm", "ensemble"}:
            self.gbm_ = HistGradientBoostingRegressor(**self.gbm_params).fit(X, target)
            self.models_.append(self.gbm_)
        if self.kind in {"ridge", "ensemble"}:
            self.ridge_ = Ridge(alpha=self.ridge_alpha).fit(X, target)
            self.models_.append(self.ridge_)
        self.n_train_rows_ = int(X.shape[0])
        return self

    def _predict_log(self, X: np.ndarray) -> np.ndarray:
        preds = [m.predict(X) for m in self.models_]
        return np.mean(preds, axis=0)

    def forecast(self, panel: Panel, t_end: int, horizon: int) -> np.ndarray:
        weekdays = panel.weekdays()
        profile = Profile.from_values(panel.values[:, :t_end])
        out = []
        for h in range(1, horizon + 1):
            target_index = t_end + h - 1
            dow = panel.date_at(target_index).weekday()
            X = origin_features(panel.values, t_end, dow, h, profile, weekdays)
            out.append(np.clip(np.expm1(self._predict_log(X)), 0.0, None))
        return np.vstack(out)
