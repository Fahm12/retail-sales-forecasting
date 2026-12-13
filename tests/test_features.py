import numpy as np

from rsf.features import Panel, Profile, origin_features, training_rows, WARMUP


def make_panel(n_skus=3, n_days=60, seed=0):
    rng = np.random.default_rng(seed)
    values = rng.integers(0, 6, size=(n_skus, n_days)).astype(float)
    dates = __import__("pandas").date_range("2026-10-01", periods=n_days, freq="D")
    return Panel(skus=[f"SKU-{i:03d}" for i in range(n_skus)], dates=dates, values=values)


def feats(panel, origin, horizon=1):
    profile = Profile.from_values(panel.values[:, :origin])
    dow = panel.date_at(origin + horizon - 1).weekday()
    return origin_features(panel.values, origin, dow, horizon, profile, panel.weekdays())


def test_features_ignore_the_future():
    panel = make_panel()
    origin = 40
    before = feats(panel, origin)
    future = panel.values.copy()
    future[:, origin:] += 1000.0  # only days at or after the origin change
    changed = Panel(panel.skus, panel.dates, future)
    after = feats(changed, origin)
    np.testing.assert_allclose(before, after)


def test_features_do_react_to_the_past():
    panel = make_panel()
    origin = 40
    before = feats(panel, origin)
    past = panel.values.copy()
    past[:, origin - 1] += 50.0
    after = feats(Panel(panel.skus, panel.dates, past), origin)
    assert not np.allclose(before, after)


def test_training_rows_stop_before_the_test_window():
    panel = make_panel(n_skus=2, n_days=50)
    t_end = 40
    X, y = training_rows(panel, t_end)
    assert X.shape[0] == y.shape[0]
    assert X.shape[1] == 15
    # last target day is t_end - 1, and the row count matches every (origin, horizon) pair
    expected = sum(min(14, t_end - o) for o in range(WARMUP, t_end)) * panel.n_skus
    assert X.shape[0] == expected
    assert np.isfinite(X).all()


def test_horizon_feature_matches_requested_step():
    panel = make_panel()
    f1 = feats(panel, 40, horizon=1)
    f7 = feats(panel, 40, horizon=7)
    assert f1[0, 11] == 1.0 and f7[0, 11] == 7.0
