"""Interactive demo: forecast one or more SKUs and get a reorder point.

Run with:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rsf.data import english_category, load_sample  # noqa: E402
from rsf.features import MAX_HORIZON, Panel  # noqa: E402
from rsf.models import BASELINES, DirectForecaster  # noqa: E402
from rsf.reorder import lead_times, reorder_table  # noqa: E402

st.set_page_config(page_title="Retail demand forecasting", page_icon="📦", layout="wide")


@st.cache_data(show_spinner=False)
def get_data():
    ds = load_sample(os.path.join(ROOT, "data", "sample"))
    purchases = pd.read_csv(os.path.join(ROOT, "data", "sample", "purchase_units.csv"),
                            parse_dates=["date"])
    return ds, purchases


@st.cache_resource(show_spinner="Training the model on the full history...")
def get_model(n_days: int, kind: str = "ensemble"):
    ds, _ = get_data()
    panel = Panel.from_dataset(ds)
    model = DirectForecaster(kind=kind).fit(panel, n_days)
    return panel, model


ds, purchases = get_data()
panel = Panel.from_dataset(ds)
items = ds.items.set_index("sku")

st.title("Retail demand forecasting")
st.caption("توقع الطلب على مستوى الصنف — بيانات حقيقية مجهولة الهوية، 60 صنف، 73 يوم")

with st.sidebar:
    st.header("Settings / الإعدادات")
    kind = st.selectbox("Model", ["ensemble", "gbm", "ridge"], index=0,
                        help="ensemble = mean of the gradient-boosting and ridge models in log space")
    horizon = st.slider("Forecast horizon (days)", 7, MAX_HORIZON, 14)
    service = st.slider("Service level", 0.80, 0.99, 0.95, step=0.01)
    default_skus = list(items.sort_values("total_units", ascending=False).index[:3])
    chosen = st.multiselect("SKUs", list(items.index), default=default_skus)
    st.caption("Data: anonymised daily units, 2026-10-01 to 2026-12-12.")

panel, model = get_model(panel.n_days, kind)
forecast = model.forecast(panel, panel.n_days, horizon)
future = pd.date_range(panel.dates[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
fc = pd.DataFrame(forecast, index=future, columns=panel.skus).T

baseline = pd.DataFrame(
    BASELINES["seasonal_naive"](panel.values, panel.n_days, horizon),
    index=future, columns=panel.skus).T

daily_mean = panel.values[:, -56:].mean(axis=1)
sigma = panel.values[:, -56:].std(axis=1)
lead = lead_times(purchases, panel.skus)
rt = reorder_table(daily_mean, sigma, ds.items, lead, service_level=service).set_index("sku")

c1, c2, c3, c4 = st.columns(4)
c1.metric("SKUs", f"{len(panel.skus)}")
c2.metric("History", f"{panel.n_days} days")
c3.metric(f"Forecast, next {horizon}d", f"{fc.values.sum():,.0f} units")
c4.metric("At or below reorder point", f"{int((rt['action'] == 'reorder').sum())} SKUs")

if not chosen:
    st.info("Pick at least one SKU in the sidebar.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Forecast", "Reorder", "How it works"])

with tab1:
    st.subheader("History and forecast")
    rows = []
    for sku in chosen:
        hist = pd.Series(panel.values[panel.skus.index(sku), -35:], index=panel.dates[-35:])
        index = hist.index.append(pd.DatetimeIndex(future))
        chart = pd.DataFrame(index=index)
        chart["history"] = hist          # ends at the last export day
        chart["forecast"] = pd.Series(fc.loc[sku].values, index=future)
        chart["seasonal naive"] = pd.Series(baseline.loc[sku].values, index=future)
        st.markdown(f"**{sku}** · {english_category(items.loc[sku, 'category'])} · unit: {items.loc[sku, 'unit']}")
        st.line_chart(chart, height=220)
        rows.append({
            "SKU": sku, "unit": items.loc[sku, "unit"],
            "last 7d (units)": round(float(panel.values[panel.skus.index(sku), -7:].mean()), 1),
            f"forecast {horizon}d": round(float(fc.loc[sku].sum()), 1),
            "seasonal naive": round(float(baseline.loc[sku].sum()), 1),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Reorder suggestions")
    st.caption("reorder point = daily mean × lead time + z × daily sigma × √lead time")
    show = rt.loc[chosen].reset_index()[[
        "sku", "category", "daily_mean", "lead_time_days", "lead_time_source", "safety_stock",
        "reorder_point", "on_hand", "reorder_level", "days_cover", "action"]]
    show["category"] = show["category"].map(english_category)
    show = show.rename(columns={
        "sku": "SKU", "category": "category", "daily_mean": "daily mean",
        "lead_time_days": "lead (days)", "lead_time_source": "lead from",
        "safety_stock": "safety stock", "reorder_point": "proposed reorder point",
        "on_hand": "on hand", "reorder_level": "business reorder level",
        "days_cover": "days of cover", "action": "action"})
    st.dataframe(show, use_container_width=True, hide_index=True)
    st.caption("The business's own reorder level is 0 for most SKUs: "
               f"{int((~rt['business_level_set']).sum())} of {len(rt)} here.")

with tab3:
    st.markdown("""
**What the model sees.** For each origin day and each horizon step it gets only
information available at the origin: means and spread over the last 7/14/28 days,
how often the SKU sold, days since its last sale, a 7-vs-7 trend, the average of the
same weekday over the last four weeks, the target weekday, whether that weekday is
Friday (the quiet day in this business), the horizon, and the SKU's own history mean,
activity rate and median.

**Why direct, not recursive.** With ten weeks of history a recursive model drifts:
each step's error feeds the next. Predicting every horizon step from the origin
removed most of that bias in backtesting.

**Honest caveats.** Ten weeks is short. Units are *shipped* units, so a day with no
order looks the same as a day with no demand. Two folds of 14 days is all the data
supports, so treat the differences between the learned variants as noise.
""")
