"""Leakage-safe features for daily SKU demand.

Every feature for the target day ``t`` is computed from columns strictly before
``t``. The same builder is used for training rows and for forecasting, so a
model cannot see the day it is predicting (see tests/test_features.py).

Forecasting is *direct*: a model predicts day ``t + h - 1`` from the history
known at origin ``t``, with ``h`` as a feature. That avoids the drift that
recursive forecasting shows on short histories.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

WARMUP = 29  # days of history needed before the first usable origin
MAX_HORIZON = 14

FEATURE_NAMES = [
    "mean7", "mean14", "mean28", "std7", "std28", "frac_active28",
    "days_since_sale", "trend_7v7", "dow_mean4w", "dow", "is_friday", "horizon",
    "sku_mean", "sku_active_rate", "sku_median",
]


@dataclass
class Panel:
    """Dense daily demand: one row per SKU, one column per calendar day."""

    skus: list[str]
    dates: pd.DatetimeIndex
    values: np.ndarray  # (n_sku, n_days)

    @property
    def n_skus(self) -> int:
        return self.values.shape[0]

    @property
    def n_days(self) -> int:
        return self.values.shape[1]

    def weekdays(self) -> np.ndarray:
        return np.array([d.weekday() for d in self.dates])

    def date_at(self, index: int) -> pd.Timestamp:
        """Calendar date for a day index, including indices past the history."""
        return self.dates[0] + pd.Timedelta(days=int(index))

    @classmethod
    def from_dataset(cls, ds) -> "Panel":
        wide = ds.wide()
        return cls(skus=list(wide.index), dates=pd.DatetimeIndex(wide.columns),
                   values=wide.to_numpy(dtype=float))


@dataclass
class Profile:
    """Per-SKU summaries of the history a model is allowed to see."""

    mean: np.ndarray
    active_rate: np.ndarray
    median: np.ndarray
    last_sale: np.ndarray  # index of the last day with a sale, -1 if never

    @classmethod
    def from_values(cls, values: np.ndarray) -> "Profile":
        active = values > 0
        last = np.where(active.any(axis=1),
                        values.shape[1] - 1 - np.argmax(active[:, ::-1], axis=1), -1)
        return cls(mean=values.mean(axis=1), active_rate=active.mean(axis=1),
                   median=np.median(values, axis=1), last_sale=last)


def origin_features(values: np.ndarray, origin: int, dow: int, horizon: int,
                    profile: Profile, weekdays: np.ndarray) -> np.ndarray:
    """Feature matrix (n_sku, n_features) for day ``origin + horizon - 1``.

    Only columns ``< origin`` are read.
    """
    n = values.shape[0]
    w = values[:, :origin]
    if w.shape[1] < 28:
        raise ValueError("need at least 28 days of history for a feature row")
    mean7 = w[:, -7:].mean(axis=1)
    mean14 = w[:, -14:].mean(axis=1)
    mean28 = w[:, -28:].mean(axis=1)
    std7 = w[:, -7:].std(axis=1)
    std28 = w[:, -28:].std(axis=1)
    frac_active = (w[:, -28:] > 0).mean(axis=1)
    days_since = np.where(profile.last_sale < 0, 28.0,
                          np.minimum(origin - profile.last_sale, 28).astype(float))
    trend = np.log1p(mean7) - np.log1p(w[:, -14:-7].mean(axis=1))
    same_dow_idx = [j for j in range(origin) if weekdays[j] == dow][-4:]
    dow_mean = w[:, same_dow_idx].mean(axis=1) if same_dow_idx else np.zeros(n)
    return np.column_stack([
        mean7, mean14, mean28, std7, std28, frac_active, days_since, trend,
        np.log1p(dow_mean), np.full(n, float(dow)), np.full(n, 1.0 if dow == 4 else 0.0),
        np.full(n, float(horizon)), np.log1p(profile.mean), profile.active_rate,
        np.log1p(profile.median),
    ])


def training_rows(panel: Panel, t_end: int, max_horizon: int = MAX_HORIZON
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Every (origin, horizon) pair whose target day is inside the training window.

    Rows are only built from history strictly before each origin, and targets
    stop at ``t_end - 1``, so nothing from the test window is used.
    """
    weekdays = panel.weekdays()
    rows, targets = [], []
    for origin in range(WARMUP, t_end):
        profile = Profile.from_values(panel.values[:, :origin])
        for horizon in range(1, min(max_horizon, t_end - origin) + 1):
            target = origin + horizon - 1
            rows.append(origin_features(panel.values, origin, weekdays[target],
                                        horizon, profile, weekdays))
            targets.append(panel.values[:, target])
    if not rows:
        raise ValueError("not enough history to build training rows")
    return np.vstack(rows), np.concatenate(targets)
