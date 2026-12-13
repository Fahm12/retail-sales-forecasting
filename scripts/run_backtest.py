#!/usr/bin/env python3
"""Backtest every model on the anonymised sample and write the artefacts.

Outputs (all reproducible from data/sample):
    reports/metrics.json             per-fold and pooled metrics per model
    reports/backtest_by_fold.csv     one row per model per fold
    reports/backtest_by_sku.csv      per-SKU errors for the shipped model
    reports/forecast_next14.csv      final 14-day forecast per SKU
    reports/reorder_suggestions.csv  proposed reorder points
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rsf.backtest import evaluate, pool_folds, rolling_folds, scale_per_sku  # noqa: E402
from rsf.data import load_sample  # noqa: E402
from rsf.features import MAX_HORIZON, Panel  # noqa: E402
from rsf.models import BASELINES, DirectForecaster  # noqa: E402
from rsf.reorder import lead_times, reorder_table  # noqa: E402

HORIZON = MAX_HORIZON
N_FOLDS = 2
SERVICE_LEVEL = 0.95
SHIPPED = "ensemble_direct"  # lowest WAPE on fold1 (validation); fold2 is the holdout
LEARNED = {
    "gbm_direct": dict(kind="gbm"),
    "ridge_direct": dict(kind="ridge"),
    "ensemble_direct": dict(kind="ensemble"),
}


def main() -> None:
    ds = load_sample(os.path.join(ROOT, "data", "sample"))
    panel = Panel.from_dataset(ds)
    skus = panel.skus
    folds = rolling_folds(panel.n_days, horizon=HORIZON, n_folds=N_FOLDS)
    purchases = pd.read_csv(os.path.join(ROOT, "data", "sample", "purchase_units.csv"),
                            parse_dates=["date"])

    rows, pooled, by_sku = [], {}, {}
    for name in list(BASELINES) + list(LEARNED):
        fold_results = []
        for fold in folds:
            if name in LEARNED:
                model = DirectForecaster(**LEARNED[name]).fit(panel, fold.train_end)
                fc = model.forecast(panel, fold.train_end, fold.horizon)
            else:
                fc = BASELINES[name](panel.values, fold.train_end, fold.horizon)
            actual = panel.values[:, fold.test_start:fold.test_end].T
            scale = scale_per_sku(panel.values, fold.train_end)
            agg, per_sku = evaluate(actual, fc, scale, skus)
            agg.update(model=name, fold=fold.name,
                       train_end=str(panel.dates[fold.train_end - 1].date()),
                       test_start=str(panel.dates[fold.test_start].date()),
                       test_end=str(panel.dates[fold.test_end - 1].date()))
            rows.append(agg)
            fold_results.append(agg)
            by_sku.setdefault(name, []).append(per_sku.assign(model=name, fold=fold.name))
        pooled[name] = pool_folds(fold_results)

    by_fold = pd.DataFrame(rows)
    by_fold.to_csv(os.path.join(ROOT, "reports", "backtest_by_fold.csv"), index=False)
    pd.concat(by_sku[SHIPPED], ignore_index=True).to_csv(
        os.path.join(ROOT, "reports", "backtest_by_sku.csv"), index=False)

    # Final forecast: fit on all 73 days, predict the 14 days after the export.
    final_model = DirectForecaster(**LEARNED[SHIPPED]).fit(panel, panel.n_days)
    forecast = final_model.forecast(panel, panel.n_days, HORIZON)
    future_dates = pd.date_range(panel.dates[-1] + pd.Timedelta(days=1), periods=HORIZON, freq="D")
    fc_df = pd.DataFrame(forecast, index=future_dates, columns=skus).T
    fc_df.index.name = "sku"
    fc_df.reset_index().melt(id_vars="sku", var_name="date",
                             value_name="forecast_units").to_csv(
        os.path.join(ROOT, "reports", "forecast_next14.csv"), index=False, date_format="%Y-%m-%d")

    # Reorder points from recent demand and the business's own columns.
    history = panel.values
    daily_mean = history[:, -56:].mean(axis=1)
    sigma = history[:, -56:].std(axis=1)
    lead = lead_times(purchases, skus)
    rt = reorder_table(daily_mean, sigma, ds.items, lead, service_level=SERVICE_LEVEL)
    rt.to_csv(os.path.join(ROOT, "reports", "reorder_suggestions.csv"), index=False)

    weekdays = panel.weekdays()
    metrics = {
        "dataset": {
            "skus": len(skus),
            "days": int(panel.n_days),
            "start": str(panel.dates[0].date()),
            "end": str(panel.dates[-1].date()),
            "total_units": float(history.sum()),
            "zero_share": float((history == 0).mean()),
            "friday_mean_units": float(history[:, weekdays == 4].sum(axis=1).mean()),
            "other_day_mean_units": float(history[:, weekdays != 4].sum(axis=1).mean()),
            "train_rows_final": int(final_model.n_train_rows_),
        },
        "folds": [{"name": f.name,
                   "train_end": str(panel.dates[f.train_end - 1].date()),
                   "test": f"{panel.dates[f.test_start].date()}..{panel.dates[f.test_end - 1].date()}",
                   "horizon": f.horizon} for f in folds],
        "models": {m: {"pooled": pooled[m],
                       "folds": [r for r in rows if r["model"] == m]} for m in pooled},
        "shipped_model": SHIPPED,
        "reorder": {
            "service_level": SERVICE_LEVEL,
            "skus_reorder": int((rt["action"] == "reorder").sum()),
            "skus_ok": int((rt["action"] == "ok").sum()),
            "business_level_set": int(rt["business_level_set"].sum()),
            "business_level_zero": int((~rt["business_level_set"]).sum()),
            "lead_time_from_purchases": int((rt["lead_time_source"] == "purchases").sum()),
            "lead_time_default": int((rt["lead_time_source"] == "default").sum()),
            "median_lead_time": float(rt["lead_time_days"].median()),
        },
    }
    with open(os.path.join(ROOT, "reports", "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, ensure_ascii=False)

    print(f"skus={len(skus)} days={panel.n_days} cells/fold={len(skus) * HORIZON}")
    print(by_fold[["model", "fold", "wape", "mase_macro", "mae", "rmse", "bias"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\npooled across folds")
    print(pd.DataFrame(pooled).T[["wape", "mase_macro", "mae", "rmse", "bias"]]
          .to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"\nshipped: {SHIPPED}; best pooled WAPE: {min(pooled, key=lambda m: pooled[m]['wape'])}")


if __name__ == "__main__":
    main()
