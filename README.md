# Retail demand forecasting on ten weeks of real retail exports

Forecast daily demand per SKU from a small distributor's own `.xls` exports, benchmark it
against honest baselines, and turn the forecast into a reorder point that sits next to the
reorder level the business already stores.

Built on **real, anonymised** sales and purchase exports from an Egyptian distribution
business: **60 SKUs, 73 days (2026-10-01 → 2026-12-12), 20,672 units**. No item names,
customer names, supplier names, invoice numbers, prices or revenue are in this repository.

**[Live dashboard →](https://fahm12.github.io/retail-sales-forecasting/)** ·
**[العربية](README.ar.md)**

![Dashboard](docs/screenshots/dashboard.png)

## The headline

| | pooled WAPE | pooled MASE | MAE (units) |
|---|---|---|---|
| `ensemble_direct` (shipped) | **0.718** | **0.713** | 2.99 |
| `ma7` (best baseline) | 0.906 | 0.888 | 3.77 |
| improvement | **20.8% lower** | 19.7% lower | 20.8% lower |

On the untouched holdout window (2026-11-29 → 2026-12-12) the shipped model scores
**WAPE 0.746** against **0.890** for the best baseline: **16.1% lower error**.

WAPE 0.718 means the model's absolute error is 71.8% of the units actually sold, summed
over 60 SKUs and 14 days. That is not a tight forecast, and it should not be read as one:
daily demand for a SKU that sells on 60% of days is mostly noise. It is, however, a
consistent 16-21% better than every baseline on every window, which is what the project
set out to test.

## Why this project

The business sells 1,124 items to 245 customers from a spreadsheet system. Two columns in
that export are meant to drive purchasing: the item's current balance and its reorder
level. In the sample of 60 SKUs, the reorder level is **set on 5 of them and zero on the
other 55**. So purchasing is run by memory, and the question behind this repo is the
practical one: *given what we sold, how much of each item should we be holding, and when
should we buy?*

## Data

The inputs are six real exports: three monthly sales files (item lines per customer
invoice, with the item's balance and reorder level) and three purchase files. The pipeline
in `rsf/data.py` handles what those files actually are: legacy BIFF `.xls` written by the
business's accounting program, tatweel-padded Arabic headers, a printer artifact in row 0,
a three-part stock string (`180 1 0`), and a couple of duplicated lines.

**What is published** (`data/sample/`, 4,380 rows):

| file | columns |
|---|---|
| `daily_units.csv` | `sku, date, units` — a dense daily calendar, zero-filled |
| `items.csv` | `sku, category, unit, reorder_level, on_hand, active_days, total_units, first_date, last_date` |
| `purchase_units.csv` | `sku, date, units` — purchase lines, used only to infer lead times |

**What is not published:** item names, customer names, supplier names, invoice numbers,
prices, discounts, revenue, phone numbers, addresses, sales reps. Item codes are replaced
by `SKU-001…SKU-060` ordered by revenue; that mapping lives only in the private
`data/private/` folder and is git-ignored.

**How the 60 were chosen.** Of 1,124 items, 373 sell on at least 8 days — the rest are
one-off or seasonal lines that cannot be forecast at all. The sample is the top 60 of those
373 by revenue. The modelling code runs unchanged on the full 373 if you point it at the
private data.

## Method

1. **Clean** (`rsf/data.py`): normalise headers, drop void and duplicate lines, aggregate
   to (SKU, day), zero-fill onto a complete calendar, carry the item's reorder level and
   on-hand snapshot through.
2. **Features** (`rsf/features.py`), computed only from days before the origin: means and
   standard deviations over 7/14/28 days, share of active days, days since the last sale, a
   7-vs-7 trend, the mean of the same weekday over the last four weeks, the target weekday,
   a Friday flag, the horizon, and the SKU's own history mean / activity rate / median.
3. **Direct multi-horizon model** (`rsf/models.py`): one row per (origin, horizon), target
   `log1p(units)`, horizon as a feature. Recursive forecasting drifted badly on this
   history — each step's error fed the next — and the direct form removed most of that
   bias. Two learners, a gradient-boosted tree model and a ridge regression on the same
   features, averaged in log space (`ensemble_direct`).
4. **Backtest** (`rsf/backtest.py`): rolling origin, two folds of 14 days, 840 forecast
   cells each. `fold1` (train to 2026-11-14) chose the model; `fold2` (train to
   2026-11-28) was touched once.
5. **Reorder points** (`rsf/reorder.py`): lead time from the median gap between purchase
   dates, safety stock from the normal approximation, compared with the business's own
   reorder level.

### Metrics

- **WAPE** = Σ|forecast − actual| / Σ actual. Unit-weighted, so a large SKU counts more
  than a small one; lower is better.
- **MASE** = MAE / in-sample seasonal-naive MAE of the same SKU. Scale-free, so it does not
  let the biggest SKUs dominate. SKUs whose history never moves have no scale and are
  excluded (58 of the 60 sample SKUs have a scale).
- **bias** = Σ(forecast − actual) / Σ actual. Positive means over-forecasting.

## Results

| fold | test window | `ensemble_direct` | `gbm_direct` | `ridge_direct` | `seasonal_naive` | `ma7` | `seasonal_mean4w` | `naive_last` |
|---|---|---|---|---|---|---|---|---|
| fold1 | 2026-11-15..2026-11-28 | 0.687 | 0.745 | 0.715 | 0.965 | 0.924 | 0.928 | 1.488 |
| fold2 | 2026-11-29..2026-12-12 | 0.746 | 0.719 | 0.791 | 0.938 | 0.890 | 0.887 | 1.168 |

| model | pooled WAPE | pooled MASE | MAE (units) | RMSE | bias |
|---|---|---|---|---|---|
| `ensemble_direct` **(shipped)** | 0.718 | 0.713 | 2.99 | 5.43 | -0.26 |
| `gbm_direct` | 0.731 | 0.718 | 3.04 | 5.59 | -0.18 |
| `ridge_direct` | 0.755 | 0.744 | 3.14 | 5.70 | -0.29 |
| `ma7` | 0.906 | 0.888 | 3.77 | 6.21 | +0.05 |
| `seasonal_mean4w` | 0.906 | 0.866 | 3.77 | 6.43 | +0.13 |
| `seasonal_naive` | 0.951 | 0.953 | 3.96 | 7.14 | +0.05 |
| `naive_last` | 1.319 | 1.265 | 5.49 | 9.26 | +0.56 |

![WAPE by model](reports/figures/model_comparison.png)

Three honest notes on the table:

- `gbm_direct` alone scored 0.719 on the holdout while the ensemble scored 0.746, and the
  ensemble was the better of the two on fold1. With 840 cells per fold that gap is inside
  the noise, and I did not re-pick the model after seeing the holdout — that would have
  turned the holdout into a third validation set.
- The baseline ordering is itself informative: a 7-day moving average (0.906) and a 4-week
  same-weekday mean (0.906) tie, and both beat copying the same weekday from last week
  (0.951). Daily demand here is lumpy enough that one same-weekday value is a worse guide
  than a recent average — which is why the learned model leans on both.
- One bug is worth naming, because it changed the story: the first version of the seasonal
  baseline averaged in the day it was forecasting. It made that baseline look 8% better
  than it is (WAPE 0.875 instead of 0.965 on fold1) and made the learned model look weaker
  than it was. A regression test now pins it.

![Forecast vs actual on the holdout](reports/figures/forecast_vs_actual.png)

![Daily demand](reports/figures/daily_units.png)

## Reorder points

`reports/reorder_suggestions.csv`, one row per SKU:

```
reorder point = ceil(daily mean × lead time + 1.645 × daily sigma × sqrt(lead time))
```

- lead time: median gap between the SKU's purchase dates (58 of 60 SKUs), 7-day default for
  the other 2, capped at 30 days; median across SKUs is 11 days.
- daily mean / sigma: last 8 weeks of units.
- 1.645 = 95% service level (configurable in the Streamlit app).

What it says about the business: **51 of 60 SKUs sit at or below their proposed reorder
point** on the 2026-12-12 stock snapshot, and the 5 SKUs that do have a reorder level set
have it far below the proposed one (median gap +76 units; 4 of the 5 are below). Either the snapshot day caught
the warehouse after a delivery cycle, or the business is running thinner than a 95% service
level implies. Both are worth a conversation with whoever buys; the point of the table is
that it makes the conversation numeric.

## Limitations

Ten weeks is short, and the repo says so rather than smoothing over it.

1. **73 days, two folds.** 840 cells per fold. Differences smaller than a few percent in
   WAPE are not distinguishable here.
2. **Shipped units are not demand.** A day with no order is recorded as 0 units, and a
   stockout is invisible. 36.7% of the panel's cells are zero. This is censored demand, and
   it makes every metric below look worse than a true demand forecast would.
3. **The model under-forecasts total volume**: pooled bias −0.26 (−0.44 on the holdout). It
   is relatively accurate per SKU but loses the biggest SKUs' peaks. A volume-level model or
   a bias correction on top is the obvious next step.
4. **Safety stock assumes independent daily demand.** Daily sigma includes the weekly cycle,
   so for lumpy SKUs the safety stock is overstated. A weekly-aggregate version would be
   more defensible.
5. **Lead times are inferred**, not supplier promises, and the on-hand figure is one
   snapshot from one day.
6. **No external regressors**: no price, promotion, holiday, weather or competitor data, and
   no customer-level modelling, though the exports have both customers and prices.
7. **One business, one season.** Nothing here proves the model transfers.

Also worth knowing: Friday is effectively a closed day in this business (2.2 units per SKU
across all Fridays versus 342 on other days). It is in the features as a flag, and any
planner should know it before trusting a 7-day average.

## Repository layout

```
rsf/                 library: data, features, models, backtest, reorder
scripts/             prepare_sample.py, run_backtest.py, make_figures.py, build_dashboard.py
app/streamlit_app.py interactive forecast + reorder view
data/sample/         anonymised sample (the only data in the repo)
reports/             metrics.json, per-fold and per-SKU errors, forecasts, figures
docs/                static dashboard for GitHub Pages
tests/               28 tests
```

## Run it

![Streamlit app](docs/screenshots/streamlit-app.png)

```bash
pip install -r requirements.txt

# reproduce every number in this README from the committed sample
python scripts/run_backtest.py
python scripts/make_figures.py
python scripts/build_dashboard.py

# interactive
streamlit run app/streamlit_app.py

# tests
python -m pytest -q
```

`scripts/run_backtest.py` prints the per-fold table, writes `reports/metrics.json`, and the
README's numbers come from that file. To rebuild the sample from the original exports (not
shipped here):

```bash
python scripts/prepare_sample.py --raw-dir /path/to/exports \
    --out-dir data/sample --private-dir data/private
```

## Tests

28 tests (`python -m pytest -q`), covering the parts that would silently produce wrong
numbers:

- **leakage**: changing days at or after the origin leaves features unchanged; changing the
  past changes them. A regression test pins the bug that first broke this project — a
  seasonal baseline that averaged in the day it was forecasting.
- **training rows** stop before the test window and cover every (origin, horizon) pair.
- **metrics** against hand-computed MAE/WAPE/bias, MASE excluding flat series, fold pooling
  summing errors rather than averaging ratios.
- **reorder maths** against the closed-form safety stock, lead-time median and fallback.
- **data cleaning**: duplicates, void lines, the three-part balance string, zero-filling,
  anonymisation, and a check that the committed sample carries no name, price or revenue
  column.

## License

MIT — see [LICENSE](LICENSE).
