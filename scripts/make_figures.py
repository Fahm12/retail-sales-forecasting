#!/usr/bin/env python3
"""Charts for the README and the dashboard, all from the written artefacts."""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rsf.data import load_sample  # noqa: E402
from rsf.features import Panel  # noqa: E402
from rsf.models import BASELINES, DirectForecaster  # noqa: E402

FIG = os.path.join(ROOT, "reports", "figures")
SHIPPED = "ensemble_direct"
LEARNED = {"gbm_direct": dict(kind="gbm"), "ridge_direct": dict(kind="ridge"),
           "ensemble_direct": dict(kind="ensemble")}


def main() -> None:
    os.makedirs(FIG, exist_ok=True)
    metrics = json.load(open(os.path.join(ROOT, "reports", "metrics.json"), encoding="utf-8"))
    ds = load_sample(os.path.join(ROOT, "data", "sample"))
    panel = Panel.from_dataset(ds)
    dates = panel.dates

    # 1. Daily demand with the backtest windows shaded.
    plt.figure(figsize=(9, 3.6))
    total = panel.values.sum(axis=0)
    plt.plot(dates, total, color="#1f4e79", lw=1.6)
    folds = metrics["folds"]
    for f, colour in zip(folds, ["#f2c14e", "#e07a5f"]):
        start, end = f["test"].split("..")
        plt.axvspan(pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1),
                    color=colour, alpha=0.25, label=f"{f['name']} test window")
    plt.title("Daily units sold, 60 anonymised SKUs (Fri = low day)")
    plt.ylabel("units")
    plt.legend(loc="upper right", fontsize=8, frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "daily_units.png"), dpi=140)
    plt.close()

    # 2. Pooled WAPE per model.
    models = metrics["models"]
    names = sorted(models, key=lambda m: models[m]["pooled"]["wape"], reverse=True)
    vals = [models[m]["pooled"]["wape"] for m in names]
    colours = ["#9aa5b1" if m not in LEARNED else "#1f4e79" for m in names]
    plt.figure(figsize=(7.5, 3.6))
    bars = plt.barh(names, vals, color=colours)
    for bar, v in zip(bars, vals):
        plt.text(v + 0.01, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8)
    plt.xlabel("pooled WAPE (lower is better)")
    plt.title("Baselines vs learned model, pooled over both folds")
    plt.xlim(0, max(vals) * 1.15)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "model_comparison.png"), dpi=140)
    plt.close()

    # 3. Holdout fold: actual vs shipped model vs best baseline, three SKUs.
    fold = [f for f in folds if f["name"] == "fold2"][0]
    t_end = panel.n_days - fold["horizon"]
    model = DirectForecaster(**LEARNED[SHIPPED]).fit(panel, t_end)
    fc_model = model.forecast(panel, t_end, fold["horizon"])
    fc_base = BASELINES["seasonal_naive"](panel.values, t_end, fold["horizon"])
    actual = panel.values[:, t_end:t_end + fold["horizon"]].T
    top = np.argsort(-panel.values[:, -56:].mean(axis=1))[:3]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=False)
    horizon_dates = dates[t_end:t_end + fold["horizon"]]
    for ax, idx in zip(axes, top):
        ax.plot(horizon_dates, actual[:, idx], "o-", color="#2b2b2b", label="actual", lw=1.6, ms=3)
        ax.plot(horizon_dates, fc_model[:, idx], "s--", color="#1f4e79", label="ensemble", lw=1.4, ms=3)
        ax.plot(horizon_dates, fc_base[:, idx], "^:", color="#e07a5f", label="seasonal naive", lw=1.2, ms=3)
        ax.set_title(panel.skus[idx], fontsize=10)
        ax.tick_params(axis="x", labelsize=7, rotation=45)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("units")
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Holdout window (fold2): top-3 SKUs by recent volume", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "forecast_vs_actual.png"), dpi=140)
    plt.close(fig)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
