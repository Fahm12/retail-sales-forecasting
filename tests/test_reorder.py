import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from rsf.reorder import lead_times, reorder_table, safety_stock


def test_safety_stock_formula():
    got = safety_stock(np.array([2.0]), np.array([9.0]), service_level=0.95)
    assert got[0] == pytest.approx(1.645 * 2.0 * 3.0, rel=1e-3)


def test_lead_time_is_median_gap_and_falls_back():
    purchases = pd.DataFrame({
        "sku": ["A", "A", "A", "B"],
        "date": pd.to_datetime(["2026-10-01", "2026-10-08", "2026-10-22", "2026-10-05"]),
        "units": [1.0, 1.0, 1.0, 1.0],
    })
    lead = lead_times(purchases, ["A", "B", "C"]).set_index("sku")
    assert lead.loc["A", "lead_time_days"] == 10.5  # gaps of 7 and 14 days -> median
    assert lead.loc["C", "lead_time_source"] == "default"
    assert lead.loc["C", "lead_time_days"] == 7.0
    assert lead.loc["B", "lead_time_source"] == "default"


def test_reorder_point_is_rounded_up_and_flags_short_stock():
    items = pd.DataFrame({"sku": ["A"], "on_hand": [5.0], "reorder_level": [0.0],
                          "unit": ["case"], "category": ["oils"]})
    lead = pd.DataFrame({"sku": ["A"], "lead_time_days": [7.0],
                         "lead_time_source": ["default"], "purchase_days": [0]})
    rt = reorder_table(np.array([3.0]), np.array([1.0]), items, lead)
    expected = np.ceil(3.0 * 7.0 + norm.ppf(0.95) * 1.0 * np.sqrt(7.0))
    assert rt.loc[0, "reorder_point"] == expected
    assert rt.loc[0, "action"] == "reorder"
    assert rt.loc[0, "days_cover"] == pytest.approx(5.0 / 3.0)
    assert rt.loc[0, "business_level_set"] == False  # noqa: E712
