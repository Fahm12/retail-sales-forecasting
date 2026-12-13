#!/usr/bin/env python3
"""Build docs/index.html: a self-contained dashboard for GitHub Pages.

Reads the artefacts written by scripts/run_backtest.py, so the page always
shows numbers that came from a real run.
"""
from __future__ import annotations

import base64
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rsf.data import english_category  # noqa: E402
DOCS = os.path.join(ROOT, "docs")


def img(name: str) -> str:
    path = os.path.join(ROOT, "reports", "figures", name)
    with open(path, "rb") as fh:
        return "data:image/png;base64," + base64.b64encode(fh.read()).decode()


def model_table(models: dict) -> str:
    order = sorted(models, key=lambda m: models[m]["pooled"]["wape"])
    rows = []
    for m in order:
        p = models[m]["pooled"]
        rows.append(
            f"<tr><td>{m}</td><td>{p['wape']:.3f}</td><td>{p['mase_macro']:.3f}</td>"
            f"<td>{p['mae']:.2f}</td><td>{p['rmse']:.2f}</td><td>{p['bias']:+.2f}</td></tr>")
    return "\n".join(rows)


def reorder_rows(rt: pd.DataFrame) -> str:
    out = []
    for _, r in rt.iterrows():
        cls = "badge-reorder" if r["action"] == "reorder" else "badge-ok"
        cover = "&infin;" if r["days_cover"] == float("inf") else f"{r['days_cover']:.1f}"
        out.append(
            f"<tr><td>{r['sku']}</td><td>{english_category(r['category'])}</td><td>{r['daily_mean']:.1f}</td>"
            f"<td>{r['lead_time_days']:.0f}</td><td>{r['safety_stock']:.0f}</td>"
            f"<td><b>{r['reorder_point']:.0f}</b></td><td>{r['on_hand']:.0f}</td>"
            f"<td>{cover}</td><td><span class='{cls}'>{r['action']}</span></td></tr>")
    return "\n".join(out)


def forecast_rows(fc: pd.DataFrame, items: pd.DataFrame, n: int = 12) -> str:
    total = fc.drop(columns=["sku"]).sum(axis=1)
    top = fc.assign(total=total).sort_values("total", ascending=False).head(n)
    days = [c for c in fc.columns if c != "sku"]
    head = "".join(f"<th>{d[5:]}</th>" for d in days)
    rows = []
    for _, r in top.iterrows():
        cells = "".join(f"<td>{r[d]:.0f}</td>" for d in days)
        rows.append(f"<tr><td>{r['sku']}</td>{cells}<td><b>{r['total']:.0f}</b></td></tr>")
    return f"<tr><th>SKU</th>{head}<th>14d</th></tr>\n" + "\n".join(rows)


def main() -> None:
    metrics = json.load(open(os.path.join(ROOT, "reports", "metrics.json"), encoding="utf-8"))
    rt = pd.read_csv(os.path.join(ROOT, "reports", "reorder_suggestions.csv"))
    fc = pd.read_csv(os.path.join(ROOT, "reports", "forecast_next14.csv"), parse_dates=["date"])
    fc_wide = fc.pivot(index="sku", columns="date", values="forecast_units").reset_index()
    fc_wide.columns = ["sku"] + [c.strftime("%Y-%m-%d") for c in fc_wide.columns[1:]]
    items = pd.read_csv(os.path.join(ROOT, "data", "sample", "items.csv"))

    models = metrics["models"]
    shipped = metrics["shipped_model"]
    base = min((m for m in models if m not in {"gbm_direct", "ridge_direct", "ensemble_direct"}),
               key=lambda m: models[m]["pooled"]["wape"])
    d = metrics["dataset"]
    rel = (models[base]["pooled"]["wape"] - models[shipped]["pooled"]["wape"]) / models[base]["pooled"]["wape"]
    fold2 = [f for f in metrics["models"][shipped]["folds"] if f["fold"] == "fold2"][0]
    fold2_base = [f for f in metrics["models"][base]["folds"] if f["fold"] == "fold2"][0]

    html = f"""<!doctype html>
<html lang="en" dir="ltr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Retail demand forecasting &middot; tawaqu' al-mabi'at</title>
<style>
  :root {{ --ink:#16202b; --muted:#5b6b7c; --line:#e2e8ef; --accent:#1f4e79; --warn:#c2410c; --ok:#15803d; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
         color:var(--ink); background:#f7f9fb; line-height:1.5; }}
  .wrap {{ max-width:1080px; margin:0 auto; padding:28px 20px 60px; }}
  header {{ background:var(--accent); color:#fff; padding:34px 20px; }}
  header .wrap {{ padding:0 20px; }}
  h1 {{ margin:0 0 6px; font-size:28px; }}
  h1 span {{ opacity:.75; font-weight:400; font-size:18px; display:block; margin-top:4px; }}
  h2 {{ font-size:19px; margin:34px 0 10px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; margin-top:-26px; }}
  .kpi {{ background:#fff; border:1px solid var(--line); border-radius:10px; padding:14px 16px; }}
  .kpi b {{ display:block; font-size:24px; color:var(--accent); }}
  .kpi small {{ color:var(--muted); }}
  .card {{ background:#fff; border:1px solid var(--line); border-radius:10px; padding:16px 18px; }}
  table {{ border-collapse:collapse; width:100%; font-size:13px; }}
  th,td {{ text-align:right; padding:6px 8px; border-bottom:1px solid var(--line); white-space:nowrap; }}
  th:first-child, td:first-child {{ text-align:left; }}
  thead th {{ color:var(--muted); font-weight:600; font-size:12px; text-transform:uppercase; letter-spacing:.02em; }}
  .scroll {{ overflow-x:auto; }}
  img {{ width:100%; height:auto; border-radius:6px; }}
  .badge-reorder {{ color:#fff; background:var(--warn); border-radius:20px; padding:1px 9px; font-size:11px; }}
  .badge-ok {{ color:#fff; background:var(--ok); border-radius:20px; padding:1px 9px; font-size:11px; }}
  footer {{ color:var(--muted); font-size:12px; margin-top:36px; border-top:1px solid var(--line); padding-top:14px; }}
</style>
</head>
<body>
<header><div class="wrap">
  <h1>Retail demand forecasting<span>60 SKUs &middot; 73 days of real, anonymised retail exports &middot; baselines vs a learned model</span></h1>
</div></header>
<div class="wrap">
  <div class="kpis">
    <div class="kpi"><b>{models[shipped]['pooled']['wape']:.3f}</b><small>pooled WAPE, shipped model</small></div>
    <div class="kpi"><b>{models[base]['pooled']['wape']:.3f}</b><small>best baseline WAPE ({base})</small></div>
    <div class="kpi"><b>{rel * 100:.1f}%</b><small>lower error than the best baseline</small></div>
    <div class="kpi"><b>{metrics['reorder']['skus_reorder']}/{d['skus']}</b><small>SKUs at or below reorder point</small></div>
  </div>

  <h2>Models, pooled over both backtest folds</h2>
  <div class="card scroll"><table>
    <thead><tr><th>model</th><th>WAPE</th><th>MASE</th><th>MAE (units)</th><th>RMSE</th><th>bias</th></tr></thead>
    <tbody>{model_table(models)}</tbody>
  </table></div>
  <p>Backtest windows: fold1 trains up to {metrics['folds'][0]['train_end']} and tests {metrics['folds'][0]['test']};
     fold2 tests {metrics['folds'][1]['test']}. Fold1 chose the model, fold2 was touched once.</p>
  <div class="card"><img src="{img('model_comparison.png')}" alt="WAPE by model"></div>

  <h2>Daily demand</h2>
  <div class="card"><img src="{img('daily_units.png')}" alt="Daily units"></div>

  <h2>Holdout window: forecast vs actual</h2>
  <div class="card"><img src="{img('forecast_vs_actual.png')}" alt="Forecast vs actual"></div>
  <p>Fold2 WAPE: {fold2['wape']:.3f} for the shipped model, {fold2_base['wape']:.3f} for {base}.</p>

  <h2>Next 14 days, highest-volume SKUs</h2>
  <div class="card scroll"><table><tbody>{forecast_rows(fc_wide, items)}</tbody></table></div>

  <h2>Reorder suggestions</h2>
  <p>Reorder point = forecast daily mean &times; lead time + 1.645 &times; daily sigma &times; &radic;lead time,
     with lead time from the median gap between purchase dates. Compared with the reorder level the business
     already stores in its own export.</p>
  <div class="card scroll"><table>
    <thead><tr><th>SKU</th><th>category</th><th>daily mean</th><th>lead (d)</th><th>safety</th>
      <th>reorder point</th><th>on hand</th><th>days cover</th><th>action</th></tr></thead>
    <tbody>{reorder_rows(rt)}</tbody>
  </table></div>

  <footer>
    Built from six real exports of a small Egyptian distribution business (Oct 1 - Dec 12, 2026), anonymised:
    no item names, customer names, supplier names, prices or revenue. Numbers above are produced by
    <code>scripts/run_backtest.py</code> and committed in <code>reports/</code>.
    <br>Source: <a href="https://github.com/Fahm12/retail-sales-forecasting">github.com/Fahm12/retail-sales-forecasting</a>
  </footer>
</div>
</body>
</html>
"""
    os.makedirs(DOCS, exist_ok=True)
    with open(os.path.join(DOCS, "index.html"), "w", encoding="utf-8") as fh:
        fh.write(html)
    print("wrote", os.path.join(DOCS, "index.html"), len(html), "bytes")


if __name__ == "__main__":
    main()
