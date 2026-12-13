"""Rolling-origin backtest and error metrics.

The history is 73 days long, so there is no room for a long test set: two folds
with a 14-day horizon is what the data honestly supports. Nothing is tuned on
the test windows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .features import Panel, WARMUP


@dataclass(frozen=True)
class Fold:
    name: str
    train_end: int  # first day index that is NOT training data
    horizon: int

    @property
    def test_start(self) -> int:
        return self.train_end

    @property
    def test_end(self) -> int:
        return self.train_end + self.horizon


def rolling_folds(n_days: int, horizon: int = 14, n_folds: int = 2) -> list[Fold]:
    """Folds ending on the last day of data, walking backwards."""
    folds = []
    for i in range(n_folds, 0, -1):
        train_end = n_days - horizon * i
        if train_end <= WARMUP + 7:
            raise ValueError("history too short for the requested folds")
        # Chronological naming: fold1 is the earliest window, foldN the latest.
        folds.append(Fold(name=f"fold{n_folds - i + 1}", train_end=train_end,
                          horizon=horizon))
    return folds


def scale_per_sku(values: np.ndarray, t_end: int, period: int = 7) -> np.ndarray:
    """MASE denominator: in-sample seasonal-naive MAE over the training window."""
    v = values[:, :t_end]
    if v.shape[1] <= period:
        return np.where(np.abs(v).mean(axis=1) > 0, np.abs(v).mean(axis=1), np.nan)
    diff = np.abs(v[:, period:] - v[:, :-period]).mean(axis=1)
    # A SKU that never moves (all zeros, or a constant series) has no scale to
    # divide by; it is excluded from MASE rather than given a fake denominator.
    return np.where(diff > 0, diff, np.nan)


def evaluate(actual: np.ndarray, forecast: np.ndarray, scale: np.ndarray,
             skus: list[str]) -> tuple[dict, pd.DataFrame]:
    """Aggregate metrics plus a per-SKU table.

    ``actual`` and ``forecast`` are (horizon, n_skus) arrays.
    """
    err = forecast - actual
    abs_err = np.abs(err)
    per_sku = pd.DataFrame({
        "sku": skus,
        "actual": actual.sum(axis=0),
        "forecast": forecast.sum(axis=0),
        "mae": abs_err.mean(axis=0),
        "rmse": np.sqrt((err ** 2).mean(axis=0)),
        "mase": abs_err.mean(axis=0) / scale,  # NaN where the SKU has no scale
        "bias": err.sum(axis=0) / np.maximum(actual.sum(axis=0), 1e-9),
    })
    per_sku["wape"] = per_sku["mae"] * len(actual) / np.maximum(per_sku["actual"], 1e-9)
    total = actual.sum()
    agg = {
        "cells": int(actual.size),
        "actual_units": float(total),
        "forecast_units": float(forecast.sum()),
        "mae": float(abs_err.mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "wape": float(abs_err.sum() / max(total, 1e-9)),
        "bias": float(err.sum() / max(total, 1e-9)),
        "mase_macro": float(np.nanmean(per_sku["mase"])),
        "mase_skus": int(np.isfinite(per_sku["mase"]).sum()),
        "wape_median_sku": float(per_sku["wape"].median()),
        "skus_zero_actual": int((per_sku["actual"] == 0).sum()),
    }
    return agg, per_sku


def pool_folds(results: list[dict]) -> dict:
    """Pool error counts across folds so the headline number is one real sum."""
    total_abs = sum(r["mae"] * r["cells"] for r in results)
    total_sq = sum(r["rmse"] ** 2 * r["cells"] for r in results)
    cells = sum(r["cells"] for r in results)
    actual = sum(r["actual_units"] for r in results)
    forecast = sum(r["forecast_units"] for r in results)
    return {
        "cells": cells,
        "actual_units": actual,
        "forecast_units": forecast,
        "mae": total_abs / cells,
        "rmse": float(np.sqrt(total_sq / cells)),
        "wape": total_abs / max(actual, 1e-9),
        "bias": (forecast - actual) / max(actual, 1e-9),
        "mase_macro": float(np.mean([r["mase_macro"] for r in results])),
        "mase_skus": int(np.mean([r["mase_skus"] for r in results])),
        "wape_median_sku": float(np.mean([r["wape_median_sku"] for r in results])),
    }
