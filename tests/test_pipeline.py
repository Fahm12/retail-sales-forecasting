"""End-to-end smoke test on the committed sample."""
import json
import os
import subprocess
import sys

import numpy as np

from rsf.data import load_sample
from rsf.features import Panel
from rsf.models import DirectForecaster

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_sample_loads_and_is_dense():
    ds = load_sample(os.path.join(HERE, "data", "sample"))
    panel = Panel.from_dataset(ds)
    assert panel.values.shape == (len(ds.items), len(ds.dates))
    assert np.isfinite(panel.values).all()
    assert panel.values.min() >= 0


def test_fit_and_forecast_on_the_real_sample():
    ds = load_sample(os.path.join(HERE, "data", "sample"))
    panel = Panel.from_dataset(ds)
    model = DirectForecaster(kind="gbm", gbm_params={"max_iter": 20}).fit(panel, panel.n_days)
    fc = model.forecast(panel, panel.n_days, 14)
    assert fc.shape == (14, len(ds.items))
    assert (fc >= 0).all()


def test_committed_metrics_are_reproducible_shape():
    with open(os.path.join(HERE, "reports", "metrics.json"), encoding="utf-8") as fh:
        metrics = json.load(fh)
    assert metrics["dataset"]["skus"] == 60
    assert metrics["dataset"]["days"] == 73
    for name, block in metrics["models"].items():
        pooled = block["pooled"]
        assert 0 < pooled["wape"] < 3
        assert pooled["cells"] == 2 * 60 * 14
        assert len(block["folds"]) == 2
    assert metrics["shipped_model"] in metrics["models"]
