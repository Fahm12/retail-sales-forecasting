import numpy as np
import pandas as pd
import pytest

from rsf.data import (anonymize, build_panel, clean_sales, make_dataset, parse_balance,
                      select_universe)


def sales_frame():
    return pd.DataFrame({
        "invoice": [1, 1, 1, 2, 2, 3],
        "item_code": ["a", "a", "b", "a", "b", "c"],
        "item_name": ["x", "x", "y", "x", "y", "z"],
        "party": ["cust1", "cust1", "cust1", "cust2", "cust2", "cust3"],
        "date": pd.to_datetime(["2026-10-01", "2026-10-01", "2026-10-02",
                                "2026-10-02", "2026-10-03", "2026-10-04"]),
        "unit": ["case", "case", "bag", "case", "bag", "kg"],
        "qty": [1.0, 2.0, 2.0, 3.0, 1.0, 5.0],
        "value": [10.0, 20.0, 20.0, 30.0, 10.0, 50.0],
        "discount": [0.0] * 6,
        "balance": ["10 0 0", "10 0 0", "4 1 0", "9 0 0", "3 1 0", "7 0 0"],
        "reorder_level": [0.0, 0.0, 2.0, 0.0, 2.0, 0.0],
        "category": ["oils", "oils", "bags", "oils", "bags", "grains"],
        "type": ["t"] * 6,
        "rep": ["r1"] * 6,
    })


def test_clean_sales_drops_duplicates_and_void_lines():
    df = sales_frame()
    df.loc[len(df)] = dict(df.iloc[0], qty=0.0)  # void line
    df.loc[len(df)] = dict(df.iloc[0])           # exact duplicate line
    cleaned = clean_sales(df)
    assert len(cleaned) == 6
    assert (cleaned["qty"] > 0).all()


def test_parse_balance_reads_leading_token():
    assert parse_balance("180 1 0") == 180.0
    assert parse_balance("") != parse_balance("")  # NaN
    assert parse_balance("x 1 0") != parse_balance("x 1 0")


def test_panel_aggregates_and_zero_fills():
    lines, meta = build_panel(clean_sales(sales_frame()))
    ds = make_dataset(lines, meta)
    wide = ds.wide()
    assert list(wide.index) == ["a", "b", "c"]
    assert wide.loc["a", "2026-10-01"] == 3.0
    assert wide.loc["c", "2026-10-02"] == 0.0  # no sale that day, still present
    assert len(ds.dates) == 4
    assert meta.set_index("item_code").loc["b", "reorder_level"] == 2.0


def test_universe_and_anonymisation():
    lines, meta = build_panel(clean_sales(sales_frame()))
    universe = select_universe(make_dataset(lines, meta).items, min_active_days=1)
    anon, mapping = anonymize(universe)
    assert set(mapping.values()) == {f"SKU-{i:03d}" for i in range(1, len(mapping) + 1)}
    assert anon["sku"].str.startswith("SKU-").all()
    # biggest item by revenue gets SKU-001
    assert mapping[universe.iloc[0]["sku"]] == "SKU-001"
    assert "item_name" not in anon.columns


def test_sample_data_carries_no_identifiers():
    import os
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(here, "data", "sample", "daily_units.csv")
    df = pd.read_csv(path)
    assert list(df.columns) == ["sku", "date", "units"]
    assert df["sku"].str.match(r"^SKU-\d{3}$").all()
    items = pd.read_csv(os.path.join(here, "data", "sample", "items.csv"))
    for banned in ("item_name", "party", "invoice", "price", "value", "revenue"):
        assert banned not in items.columns
        assert banned not in df.columns
    assert (df["units"] >= 0).all()
