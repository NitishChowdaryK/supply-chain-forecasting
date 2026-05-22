"""Generate data + run a quick sanity check of all models end-to-end.

Usage:
    python run_pipeline.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from data import generate_bom, generate_demand, generate_skus
from src.forecasting import arima_model, econometric, evaluate
from src.inventory import eoq as eoq_mod
from src.inventory import reorder_point, safety_stock
from src.process_maps import export, graph

OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def main() -> None:
    print("== Generating synthetic data ==")
    generate_skus.main()
    generate_bom.main()
    demand = generate_demand.main()

    print("\n== Fitting models for first FG SKU ==")
    sku = demand.sku_id.iloc[0]
    df = demand[demand.sku_id == sku].sort_values("date").reset_index(drop=True)
    train, test = evaluate.train_test_split_ts(df, horizon=28)

    series = train.set_index("date")["demand_units"]
    arima_res = arima_model.fit_sarima(series)
    fc = arima_model.forecast(arima_res, steps=28)
    print(f"SARIMA metrics for {sku}: "
          f"{evaluate.metrics(test.demand_units.values, fc.yhat.values)}")

    elastic = econometric.fit_elasticity(train)
    print(f"Elasticity: {elastic.elasticity:.3f} "
          f"(95% CI {elastic.elasticity_ci}), R^2={elastic.r2:.3f}")

    print("\n== Inventory policy ==")
    avg_d = float(df.demand_units.mean())
    std_d = float(df.demand_units.std())
    ss = safety_stock.safety_stock(0.95, std_d, 14, 1.0, avg_d)
    rop = reorder_point.reorder_point(avg_d, 14, ss)
    q = eoq_mod.eoq(avg_d * 365, 75, 5.0)
    print(f"SS={ss:.0f}, ROP={rop:.0f}, EOQ={q:.0f}")

    print("\n== Process map exports ==")
    g = graph.supply_chain_graph()
    (OUT / "process.mmd").write_text(export.to_mermaid(g), encoding="utf-8")
    (OUT / "process.dot").write_text(export.to_dot(g), encoding="utf-8")
    export.to_lucidchart_csv(g, OUT / "process_lucidchart.csv")
    print(f"Process map artifacts written to {OUT}")

    print("\nAll good. Run `streamlit run app/streamlit_app.py` for the dashboard.")


if __name__ == "__main__":
    main()
