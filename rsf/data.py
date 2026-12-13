"""Load the private retail exports, clean them, and build a daily demand panel.

The raw inputs are six .xls exports from a small distribution business: three
sales files (item lines per customer invoice) and three purchase files. Nothing
in this module writes names or prices to the published sample; see
``anonymize`` and ``build_sample``.
"""

from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

TATWEEL = "\u0640"

# Column names in the exports carry tatweel padding (الكــــــود), so every
# header is normalised before it is mapped.
CANON = {
    "الفاتوره": "invoice",
    "الفاتورة": "invoice",
    "الكود": "item_code",
    "اسمالصنف": "item_name",
    "الاسم": "party",
    "التاريخ": "date",
    "الوحده": "unit",
    "الكميه": "qty",
    "السعر": "price",
    "الخصم": "discount",
    "قيمه": "value",
    "الرصيدالحالي": "balance",
    "الرصيدالحالى": "balance",
    "حدالطلب": "reorder_level",
    "القسم": "category",
    "النوع": "type",
    "المندوب": "rep",
    "الضريبه": "tax",
    "اسمالمخزن": "warehouse",
}

REQUIRED = ("item_code", "date", "qty", "value")

# The exports store category names in Arabic. The UI and the dashboard show them
# in English so the screenshots and the tables read the same for every visitor;
# the committed data keeps the original values.
CATEGORY_EN = {
    "المجمدات": "Frozen",
    "الصوصات": "Sauces",
    "صوصات الجبن": "Cheese sauces",
    "الزيوت": "Oils",
    "الدقيق": "Flour",
    "المشروبات والمياه": "Drinks & water",
    "الالبان والعصائر": "Dairy & juices",
    "التعبئة والتغليف": "Packaging",
    "التوابل والبهارات": "Spices",
    "الكافين": "Caffeine",
    "المناديل والورقيات": "Tissues & paper",
    "البقالة": "Groceries",
    "الشوكلاتة وصوصات الفواكة": "Chocolate & fruit sauces",
}


def english_category(name: object) -> str:
    """English display label for an Arabic category name, else 'Other'."""
    key = str(name).strip()
    return CATEGORY_EN.get(key, "Other" if key else "Other")


_LETTER_VARIANTS = str.maketrans({"\u0629": "\u0647", "\u0649": "\u064a",
                                  "\u0623": "\u0627", "\u0625": "\u0627", "\u0622": "\u0627"})


def _norm_header(h: object) -> str:
    """Strip tatweel and spaces, and fold Arabic letter variants."""
    return re.sub(r"[\u0640\s\u00a0]+", "", str(h)).translate(_LETTER_VARIANTS)


def _read_sheet(path: str) -> tuple[pd.DataFrame, int]:
    """Read the first sheet of a legacy .xls export into a raw frame."""
    import xlrd

    wb = xlrd.open_workbook(path)
    sh = wb.sheet_by_index(0)
    # Row 0 is a printer artifact (DOCVARIABLE ...), row 1 is the real header.
    header = [str(sh.cell_value(1, c)) for c in range(sh.ncols)]
    rows = []
    for r in range(2, sh.nrows):
        row = [sh.cell_value(r, c) for c in range(sh.ncols)]
        if not any(str(v).strip() for v in row):
            continue
        rows.append(row)
    return pd.DataFrame(rows, columns=header), wb.datemode


def _standardize(df: pd.DataFrame, datemode: int) -> pd.DataFrame:
    import xlrd

    renamed = {}
    for col in df.columns:
        key = _norm_header(col)
        if key in CANON:
            renamed[col] = CANON[key]
    out = df.rename(columns=renamed).copy()
    if "date" not in out.columns:
        raise ValueError("export has no date column")

    def to_date(v):
        try:
            return xlrd.xldate.xldate_as_datetime(float(v), datemode).date()
        except Exception:
            return pd.NaT

    out["date"] = pd.to_datetime(out["date"].map(to_date))
    out["item_code"] = out.get("item_code", pd.Series(dtype=object)).astype(str).str.strip()
    for col in ("qty", "value", "price", "discount", "reorder_level"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["date"])
    out = out[out["item_code"].str.len() > 0]
    for col in ("item_name", "party", "unit", "category", "type", "rep"):
        if col in out.columns:
            out[col] = out[col].astype(str).str.strip()
    return out


def read_exports(raw_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (sales_lines, purchase_lines) from a directory of .xls exports.

    Sales and purchases are told apart by the tax column, which only the
    purchase export carries, and by the file name as a fallback.
    """
    sales, purchases = [], []
    paths = sorted(glob.glob(os.path.join(raw_dir, "*.xls")))
    if not paths:
        raise FileNotFoundError(f"no .xls exports found in {raw_dir!r}")
    for path in paths:
        raw, datemode = _read_sheet(path)
        df = _standardize(raw, datemode)
        is_purchase = ("tax" in df.columns) or ("مشتريات" in os.path.basename(path))
        df["source_file"] = os.path.basename(path)
        (purchases if is_purchase else sales).append(df)
    if not sales:
        raise ValueError("no sales export recognised")
    return pd.concat(sales, ignore_index=True), pd.concat(purchases, ignore_index=True)


def clean_sales(sales: pd.DataFrame) -> pd.DataFrame:
    """Drop void lines and duplicates; keep positive-quantity sales only."""
    df = sales.copy()
    df = df.dropna(subset=["qty", "value"])
    df = df[(df["qty"] > 0) & (df["value"] >= 0)]
    # The export repeats a few lines verbatim; key them out.
    key = ["invoice", "item_code", "date", "qty", "value"] if "invoice" in df.columns else [
        "item_code", "date", "qty", "value"]
    df = df.drop_duplicates(subset=key)
    return df.sort_values(["date", "item_code"]).reset_index(drop=True)


def parse_balance(bal: object) -> float:
    """The export stores on-hand stock as a three-part string, e.g. '180 1 0'.

    The leading token is the quantity in the item's own unit; the trailing
    tokens are not documented in the export, so only the first is used.
    """
    if bal is None:
        return float("nan")
    parts = str(bal).split()
    if not parts:
        return float("nan")
    try:
        return float(parts[0])
    except ValueError:
        return float("nan")


@dataclass
class Dataset:
    """A cleaned daily demand panel plus its item metadata."""

    panel: pd.DataFrame  # sku, date, units
    items: pd.DataFrame  # sku + static attributes
    dates: pd.DatetimeIndex

    def wide(self) -> pd.DataFrame:
        """SKU x date matrix of daily units, zero-filled."""
        return (self.panel.pivot(index="sku", columns="date", values="units")
                .reindex(index=self.skus, columns=self.dates)
                .fillna(0.0))

    @property
    def skus(self) -> list[str]:
        return list(self.items["sku"])


def build_panel(sales: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate cleaned sales lines to (item_code, date) and item metadata."""
    lines = sales.groupby(["item_code", "date"], as_index=False).agg(
        units=("qty", "sum"), revenue=("value", "sum"), n_lines=("qty", "size")
    )
    last = sales.sort_values("date").groupby("item_code").tail(1).set_index("item_code")
    meta = sales.groupby("item_code").agg(
        category=("category", lambda s: s.dropna().astype(str).iloc[-1] if len(s.dropna()) else ""),
        unit=("unit", lambda s: s.dropna().astype(str).iloc[-1] if len(s.dropna()) else ""),
        total_units=("qty", "sum"),
        total_revenue=("value", "sum"),
        active_days=("date", "nunique"),
        first_date=("date", "min"),
        last_date=("date", "max"),
    )
    reorder = sales.dropna(subset=["reorder_level"]).groupby("item_code")["reorder_level"].max()
    meta["reorder_level"] = reorder.reindex(meta.index).fillna(0.0)
    meta["on_hand"] = last["balance"].map(parse_balance).reindex(meta.index)
    meta = meta.reset_index()
    return lines, meta


def make_dataset(lines: pd.DataFrame, meta: pd.DataFrame) -> Dataset:
    """Zero-fill the panel onto a complete daily calendar for every item."""
    dates = pd.date_range(lines["date"].min(), lines["date"].max(), freq="D")
    panel = lines.rename(columns={"item_code": "sku"})[["sku", "date", "units"]]
    items = meta.rename(columns={"item_code": "sku"}).copy()
    return Dataset(panel=panel, items=items, dates=dates)


def select_universe(items: pd.DataFrame, min_active_days: int = 8) -> pd.DataFrame:
    """Items with enough selling days to be forecastable at all."""
    keep = items[items["active_days"] >= min_active_days].copy()
    return keep.sort_values("total_revenue", ascending=False).reset_index(drop=True)


def anonymize(items: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Replace real item codes with SKU-### ordered by revenue.

    The mapping is returned so the private pipeline can keep it; it is never
    written into the repository.
    """
    order = items.sort_values(["total_revenue", "sku"], ascending=[False, True])["sku"].tolist()
    mapping = {code: f"SKU-{i:03d}" for i, code in enumerate(order, start=1)}
    return items.assign(sku=items["sku"].map(mapping)), mapping


def build_sample(raw_dir: str, out_dir: str, *, min_active_days: int = 8,
                 n_sample_skus: int = 60, private_dir: str | None = None) -> dict:
    """Turn raw exports into the anonymised sample that ships with the repo.

    Published columns: SKU id, date, units, category, unit, reorder level and
    the on-hand snapshot. No names, no prices, no revenue, no invoice numbers.
    """
    sales_raw, purchases_raw = read_exports(raw_dir)
    sales = clean_sales(sales_raw)
    lines, meta = build_panel(sales)
    ds = make_dataset(lines, meta)
    universe = select_universe(ds.items, min_active_days)
    universe, mapping = anonymize(universe)
    keep = set(universe["sku"].head(n_sample_skus))

    panel = ds.panel[ds.panel["sku"].isin(mapping)].copy()
    panel["sku"] = panel["sku"].map(mapping)
    panel = panel[panel["sku"].isin(keep)].sort_values(["date", "sku"])

    # Rebuild a complete calendar for the kept SKUs so the sample is dense.
    grid = pd.MultiIndex.from_product([sorted(keep), ds.dates], names=["sku", "date"])
    panel = (panel.set_index(["sku", "date"]).reindex(grid, fill_value=0.0)
             .reset_index().rename(columns={"units": "units"}))
    panel["units"] = panel["units"].fillna(0.0)

    items = universe[universe["sku"].isin(keep)].copy()
    items["reorder_level"] = items["reorder_level"].fillna(0.0)
    items["on_hand"] = items["on_hand"].fillna(0.0)
    item_cols = ["sku", "category", "unit", "reorder_level", "on_hand",
                 "active_days", "total_units", "first_date", "last_date"]
    items = items[item_cols].sort_values("sku")

    os.makedirs(out_dir, exist_ok=True)
    panel.to_csv(os.path.join(out_dir, "daily_units.csv"), index=False,
                 date_format="%Y-%m-%d")
    items.to_csv(os.path.join(out_dir, "items.csv"), index=False, date_format="%Y-%m-%d")

    # Purchases: only the lead-time inputs survive, keyed by the same SKU ids.
    purchases = purchases_raw.copy()
    purchases["item_code"] = purchases["item_code"].astype(str).str.strip()
    purchases = purchases[purchases["item_code"].isin(mapping)].copy()
    purchases["sku"] = purchases["item_code"].map(mapping)
    purchases = purchases[purchases["sku"].isin(keep)]
    purchase_lines = purchases[["sku", "date", "qty"]].rename(columns={"qty": "units"})
    purchase_lines = (purchase_lines.groupby(["sku", "date"], as_index=False)["units"].sum()
                      .sort_values(["date", "sku"]))
    purchase_lines.to_csv(os.path.join(out_dir, "purchase_units.csv"), index=False,
                          date_format="%Y-%m-%d")

    if private_dir:
        os.makedirs(private_dir, exist_ok=True)
        pd.Series(mapping).rename("sku").to_csv(os.path.join(private_dir, "sku_mapping.csv"),
                                                index_label="item_code")

    return {
        "raw_lines": int(len(sales_raw)),
        "clean_lines": int(len(sales)),
        "items_total": int(len(meta)),
        "items_universe": int(len(universe)),
        "sample_skus": int(len(keep)),
        "dates": int(len(ds.dates)),
        "start": str(ds.dates.min().date()),
        "end": str(ds.dates.max().date()),
        "purchase_lines_sample": int(len(purchase_lines)),
    }


def load_sample(data_dir: str) -> Dataset:
    """Load the committed anonymised sample as a Dataset."""
    panel = pd.read_csv(os.path.join(data_dir, "daily_units.csv"), parse_dates=["date"])
    items = pd.read_csv(os.path.join(data_dir, "items.csv"), parse_dates=["first_date", "last_date"])
    dates = pd.date_range(panel["date"].min(), panel["date"].max(), freq="D")
    return Dataset(panel=panel, items=items, dates=dates)
