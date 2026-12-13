import numpy as np
import pandas as pd
import pytest

from rsf.features import Panel
from rsf.models import (DirectForecaster, moving_average, naive_last, seasonal_mean,
                        seasonal_naive)


def series(values):
    return np.array([values], dtype=float)


def test_naive_last_repeats_last_day():
    v = series([1, 2, 3, 4])
    out = naive_last(v, 4, 3)
    assert out.shape == (3, 1)
    np.testing.assert_allclose(out[:, 0], [4, 4, 4])


def test_moving_average_uses_only_past_window():
    v = series([10, 20, 30, 40, 999])
    out = moving_average(v, 4, 2, window=2)
    np.testing.assert_allclose(out[:, 0], [35, 35])


def test_seasonal_naive_is_seven_days_back():
    v = series(list(range(20)))
    out = seasonal_naive(v, 14, 3)
    np.testing.assert_allclose(out[:, 0], [7, 8, 9])


def test_seasonal_mean_never_reads_the_target_day():
    """Regression test: an early version averaged in the day being forecast."""
    v = series([float(i) for i in range(20)])
    out = seasonal_mean(v, 14, 1, period=7, weeks=4)
    # same weekday over the four weeks before day 14 -> days 7, 0 (and none earlier)
    assert out[0, 0] == pytest.approx(np.mean([v[0, 7], v[0, 0]]))
    changed = v.copy()
    changed[0, 14] = 1e6
    out2 = seasonal_mean(changed, 14, 1, period=7, weeks=4)
    np.testing.assert_allclose(out, out2)


def test_direct_forecaster_shapes_and_non_negativity():
    rng = np.random.default_rng(1)
    values = rng.integers(0, 8, size=(4, 50)).astype(float)
    dates = pd.date_range("2026-10-01", periods=50, freq="D")
    panel = Panel([f"SKU-{i:03d}" for i in range(4)], dates, values)
    model = DirectForecaster(kind="ensemble").fit(panel, 40)
    fc = model.forecast(panel, 40, 7)
    assert fc.shape == (7, 4)
    assert np.isfinite(fc).all()
    assert (fc >= 0).all()


def test_unknown_kind_is_rejected():
    with pytest.raises(ValueError):
        DirectForecaster(kind="magic")


def test_baselines_work_past_the_end_of_the_data():
    """The app forecasts after the last export day; baselines must not raise."""
    v = series([float(i) for i in range(20)])
    out = seasonal_naive(v, 20, 14)
    assert out.shape == (14, 1)
    # day 20 (first future day) borrows day 13, day 26 borrows day 19
    assert out[0, 0] == 13.0
    assert out[6, 0] == 19.0
    assert out[7, 0] == 13.0  # one week past the end: same weekday, a week earlier
    mean_out = seasonal_mean(v, 20, 14)
    assert mean_out.shape == (14, 1)
    assert np.isfinite(mean_out).all()
