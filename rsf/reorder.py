"""Reorder points from the forecast, tied back to the business's own columns.

The exports carry two item-level columns the business already uses: a reorder
level and the on-hand balance. Most items have the reorder level set to zero,
so this module proposes one from the forecast instead of guessing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

DEFAULT_LEAD_TIME = 7.0
MAX_LEAD_TIME = 30.0


def lead_times(purchases: pd.DataFrame, skus: list[str], *,
               default: float = DEFAULT_LEAD_TIME,
               cap: float = MAX_LEAD_TIME) -> pd.DataFrame:
    """Median days between distinct purchase dates per SKU.

    Falls back to ``default`` when a SKU has fewer than two purchase days, and
    caps at ``cap`` days so one odd gap cannot blow up a reorder point.
    """
    rows = []
    if not purchases.empty:
        for sku, dates in purchases.groupby("sku")["date"]:
            days = np.sort(pd.to_datetime(pd.Series(dates)).dt.normalize().unique())
            gaps = np.diff(days).astype("timedelta64[D]").astype(float)
            gaps = gaps[gaps > 0]
            if len(gaps) >= 1:
                rows.append({"sku": sku, "lead_time_days": float(np.median(gaps)),
                             "purchase_days": int(len(days))})
    table = pd.DataFrame(rows, columns=["sku", "lead_time_days", "purchase_days"])
    table = pd.DataFrame({"sku": skus}).merge(table, on="sku", how="left")
    table["purchase_days"] = table["purchase_days"].fillna(0).astype(int)
    table["lead_time_days"] = table["lead_time_days"].clip(1, cap)
    table["lead_time_source"] = np.where(table["lead_time_days"].isna(), "default", "purchases")
    table["lead_time_days"] = table["lead_time_days"].fillna(default)
    return table


def safety_stock(sigma_daily: np.ndarray, lead_time: np.ndarray,
                 service_level: float = 0.95) -> np.ndarray:
    """Normal-approximation safety stock over the lead time."""
    z = norm.ppf(service_level)
    return z * np.asarray(sigma_daily, dtype=float) * np.sqrt(np.asarray(lead_time, dtype=float))


def reorder_table(daily_mean: np.ndarray, sigma_daily: np.ndarray, items: pd.DataFrame,
                  lead: pd.DataFrame, service_level: float = 0.95) -> pd.DataFrame:
    """Proposed reorder point next to the business's own reorder level."""
    df = items[["sku", "on_hand", "reorder_level", "unit", "category"]].copy()
    df = df.merge(lead[["sku", "lead_time_days", "lead_time_source", "purchase_days"]],
                  on="sku", how="left")
    df["daily_mean"] = np.asarray(daily_mean, dtype=float)
    df["daily_sigma"] = np.asarray(sigma_daily, dtype=float)
    df["lead_time_days"] = df["lead_time_days"].fillna(DEFAULT_LEAD_TIME)
    df["demand_over_lead"] = df["daily_mean"] * df["lead_time_days"]
    df["safety_stock"] = safety_stock(df["daily_sigma"], df["lead_time_days"], service_level)
    df["reorder_point"] = np.ceil(df["demand_over_lead"] + df["safety_stock"])
    df["days_cover"] = np.where(df["daily_mean"] > 0, df["on_hand"] / df["daily_mean"], np.inf)
    df["action"] = np.where(df["on_hand"] <= df["reorder_point"], "reorder", "ok")
    df["business_level_set"] = df["reorder_level"] > 0
    df["gap_vs_business"] = df["reorder_point"] - df["reorder_level"]
    return df.sort_values(["action", "days_cover"], ascending=[True, True]).reset_index(drop=True)
