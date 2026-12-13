import numpy as np
import pytest

from rsf.backtest import evaluate, pool_folds, rolling_folds, scale_per_sku
from rsf.features import WARMUP


def test_folds_are_ordered_and_do_not_overlap():
    folds = rolling_folds(73, horizon=14, n_folds=2)
    assert [f.name for f in folds] == ["fold1", "fold2"]
    assert folds[0].test_end == folds[1].test_start
    for f in folds:
        assert f.train_end > WARMUP
        assert f.test_start == f.train_end
        assert f.test_end - f.test_start == f.horizon


def test_too_short_history_is_refused():
    import pytest
    with pytest.raises(ValueError):
        rolling_folds(40, horizon=14, n_folds=3)


def test_metrics_match_hand_computation():
    actual = np.array([[1.0, 2.0], [3.0, 4.0]])
    forecast = np.array([[2.0, 2.0], [1.0, 6.0]])
    scale = np.array([1.0, 1.0])
    agg, per_sku = evaluate(actual, forecast, scale, ["a", "b"])
    # errors: +1, 0, -2, +2 -> mae 5/4, wape 5/10, bias +1/10
    assert agg["mae"] == 1.25
    assert agg["wape"] == 0.5
    assert agg["bias"] == pytest.approx(0.1)
    assert agg["cells"] == 4
    assert per_sku["actual"].tolist() == [4.0, 6.0]
    assert per_sku["forecast"].tolist() == [3.0, 8.0]


def test_mase_ignores_skus_without_scale():
    actual = np.array([[0.0, 2.0], [0.0, 2.0]])
    forecast = np.array([[0.0, 1.0], [0.0, 1.0]])
    scale = np.array([np.nan, 2.0])
    agg, _ = evaluate(actual, forecast, scale, ["flat", "real"])
    assert agg["mase_skus"] == 1
    assert agg["mase_macro"] == 0.5


def test_scale_is_nan_for_a_flat_series():
    values = np.zeros((2, 20))
    values[1, :] = np.arange(20) % 3
    scale = scale_per_sku(values, 20)
    assert np.isnan(scale[0])
    assert scale[1] > 0


def test_pooling_adds_errors_not_averages_ratios():
    a = {"cells": 4, "actual_units": 10.0, "forecast_units": 12.0, "mae": 1.0,
         "rmse": 2.0, "wape": 0.4, "bias": 0.2, "mase_macro": 1.0, "wape_median_sku": 0.3,
         "mase_skus": 2}
    b = dict(a, actual_units=30.0, forecast_units=30.0, mae=2.0, rmse=3.0, wape=2.0 / 3,
             bias=0.0, mase_macro=2.0, wape_median_sku=0.5)
    pooled = pool_folds([a, b])
    assert pooled["cells"] == 8
    assert pooled["mae"] == 1.5
    assert pooled["wape"] == 12.0 / 40.0
    assert pooled["bias"] == 2.0 / 40.0
