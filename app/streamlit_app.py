"""Supply chain analytics dashboard."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.forecasting import arima_model, econometric, evaluate, prophet_model
from src.inventory import eoq as eoq_mod
from src.inventory import reorder_point, safety_stock
from src.process_maps import export, graph

DATA = ROOT / "data" / "synthetic"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

st.set_page_config(page_title="Supply Chain Analytics", layout="wide")


@st.cache_data
def load_data():
    skus = pd.read_csv(DATA / "skus.csv")
    bom = pd.read_csv(DATA / "bom.csv")
    demand = pd.read_csv(DATA / "demand.csv", parse_dates=["date"])
    return skus, bom, demand


def _check_data():
    needed = ["skus.csv", "bom.csv", "demand.csv"]
    missing = [n for n in needed if not (DATA / n).exists()]
    if missing:
        st.error(
            "Missing data files: " + ", ".join(missing)
            + "\n\nRun:\n  python -m data.generate_skus\n"
            "  python -m data.generate_bom\n  python -m data.generate_demand"
        )
        st.stop()


_check_data()
skus, bom, demand = load_data()

st.title("Supply Chain Analytics & Demand Forecasting")
st.caption("Synthetic data | ARIMA + Prophet + Econometric models | Inventory optimization | Process map export")

tab_data, tab_fcst, tab_inv, tab_pm = st.tabs(
    ["Data", "Forecast", "Inventory", "Process Map"]
)

# ---------------- Data tab ----------------
with tab_data:
    c1, c2, c3 = st.columns(3)
    c1.metric("SKUs", len(skus))
    c2.metric("BOM rows", len(bom))
    c3.metric("Demand obs.", f"{len(demand):,}")

    st.subheader("SKU master")
    sku_type = st.selectbox("Filter by type", ["All", "FG", "SA", "RM"])
    view = skus if sku_type == "All" else skus[skus.sku_type == sku_type]
    st.dataframe(view, use_container_width=True, height=300)

    st.subheader("BOM (parent → child)")
    st.dataframe(bom, use_container_width=True, height=250)

    st.subheader("Demand sample")
    fg = skus[skus.sku_type == "FG"].sku_id.tolist()
    sku = st.selectbox("SKU", fg, key="data-sku")
    d = demand[demand.sku_id == sku]
    fig = px.line(d, x="date", y="demand_units", title=f"{sku} demand")
    st.plotly_chart(fig, use_container_width=True)

# ---------------- Forecast tab ----------------
with tab_fcst:
    fg = skus[skus.sku_type == "FG"].sku_id.tolist()
    col_l, col_r = st.columns([1, 3])
    with col_l:
        sku = st.selectbox("SKU", fg, key="fcst-sku")
        horizon = st.slider("Forecast horizon (days)", 7, 90, 28)
        model_choice = st.radio(
            "Model",
            ["ARIMA (SARIMA)", "Prophet", "Econometric (price elasticity)"],
        )
        run = st.button("Fit & forecast", type="primary")

    with col_r:
        if run:
            df = demand[demand.sku_id == sku].sort_values("date").reset_index(drop=True)
            train, test = evaluate.train_test_split_ts(df, horizon=horizon)

            if model_choice.startswith("ARIMA"):
                series = train.set_index("date")["demand_units"]
                with st.spinner("Fitting SARIMA..."):
                    res = arima_model.fit_sarima(series)
                    fc = arima_model.forecast(res, steps=horizon)
                fig = go.Figure()
                fig.add_scatter(x=train.date, y=train.demand_units, name="train")
                fig.add_scatter(x=test.date, y=test.demand_units, name="actual")
                fig.add_scatter(x=fc.date, y=fc.yhat, name="forecast")
                fig.add_scatter(x=fc.date, y=fc.yhat_upper, name="upper",
                                line={"dash": "dot"})
                fig.add_scatter(x=fc.date, y=fc.yhat_lower, name="lower",
                                line={"dash": "dot"})
                st.plotly_chart(fig, use_container_width=True)
                m = evaluate.metrics(test.demand_units.values, fc.yhat.values)
                st.write({k: round(v, 2) for k, v in m.items()})

            elif model_choice == "Prophet":
                if not prophet_model.PROPHET_AVAILABLE:
                    st.warning("Prophet not installed. Try `pip install prophet`.")
                else:
                    with st.spinner("Fitting Prophet..."):
                        m = prophet_model.fit_prophet(train)
                        fc = prophet_model.forecast_prophet(
                            m,
                            future_price=float(train.unit_price.tail(30).mean()),
                            future_promo_rate=float(train.promo_flag.mean()),
                            steps=horizon,
                            last_date=train.date.max(),
                        )
                    fig = go.Figure()
                    fig.add_scatter(x=train.date, y=train.demand_units, name="train")
                    fig.add_scatter(x=test.date, y=test.demand_units, name="actual")
                    fig.add_scatter(x=fc.date, y=fc.yhat, name="forecast")
                    st.plotly_chart(fig, use_container_width=True)
                    metrics = evaluate.metrics(test.demand_units.values,
                                               fc.yhat.values)
                    st.write({k: round(v, 2) for k, v in metrics.items()})

            else:  # Econometric
                with st.spinner("Fitting OLS (log-log w/ HAC SEs)..."):
                    res = econometric.fit_elasticity(train)
                c1, c2, c3 = st.columns(3)
                c1.metric("Price elasticity", f"{res.elasticity:.2f}")
                c2.metric("95% CI",
                          f"[{res.elasticity_ci[0]:.2f}, {res.elasticity_ci[1]:.2f}]")
                c3.metric("Promo lift", f"{res.promo_lift_pct * 100:.1f}%")
                st.metric("R²", f"{res.r2:.3f}")
                st.subheader("Coefficient table")
                st.dataframe(econometric.summary_table(res), use_container_width=True)
                st.caption("Negative elasticity → demand falls when price rises. "
                           "HAC (Newey-West) standard errors handle autocorrelation.")

# ---------------- Inventory tab ----------------
with tab_inv:
    st.subheader("Inventory policy calculator")
    fg = skus[skus.sku_type == "FG"].sku_id.tolist()
    sku = st.selectbox("SKU", fg, key="inv-sku")
    sku_row = skus[skus.sku_id == sku].iloc[0]
    series = demand[demand.sku_id == sku]["demand_units"]
    avg_d = float(series.mean())
    std_d = float(series.std())
    annual_d = avg_d * 365

    c1, c2 = st.columns(2)
    service_level = c1.slider("Service level", 0.80, 0.999, 0.95, step=0.005)
    lead_time = c2.number_input("Lead time (days)",
                                value=float(sku_row.lead_time_days), min_value=1.0)
    lead_std = c1.number_input("Lead time std (days)", value=1.0, min_value=0.0)
    order_cost = c2.number_input("Order cost ($/order)", value=75.0, min_value=0.0)
    holding_cost = c1.number_input(
        "Annual holding cost per unit ($)",
        value=float(round(sku_row.unit_cost * 0.25, 2)), min_value=0.01,
    )

    ss = safety_stock.safety_stock(service_level, std_d, lead_time, lead_std, avg_d)
    rop = reorder_point.reorder_point(avg_d, lead_time, ss)
    q = eoq_mod.eoq(annual_d, order_cost, holding_cost)
    target = reorder_point.target_stock_level(rop, q)
    holding = eoq_mod.annual_holding_cost(q, holding_cost)
    ordering = eoq_mod.annual_ordering_cost(annual_d, q, order_cost)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Safety stock", f"{ss:,.0f}")
    m2.metric("Reorder point", f"{rop:,.0f}")
    m3.metric("EOQ", f"{q:,.0f}")
    m4.metric("Order-up-to", f"{target:,.0f}")

    st.markdown(
        f"**Annual ordering cost:** ${ordering:,.2f}  \n"
        f"**Annual holding cost:** ${holding:,.2f}  \n"
        f"**Total inventory cost:** ${ordering + holding:,.2f}"
    )

# ---------------- Process Map tab ----------------
with tab_pm:
    g = graph.supply_chain_graph()

    st.subheader("Process flow (Mermaid)")
    mermaid_src = export.to_mermaid(g)
    st.code(mermaid_src, language="text")
    st.caption("Paste into any Mermaid renderer (GitHub, Notion, mermaid.live).")

    st.subheader("Downloads")
    dot_path = OUT / "process.dot"
    csv_path = OUT / "process_lucidchart.csv"
    mmd_path = OUT / "process.mmd"
    dot_path.write_text(export.to_dot(g), encoding="utf-8")
    mmd_path.write_text(mermaid_src, encoding="utf-8")
    export.to_lucidchart_csv(g, csv_path)

    c1, c2, c3 = st.columns(3)
    c1.download_button("Mermaid (.mmd)", mmd_path.read_text(encoding="utf-8"),
                       file_name="process.mmd")
    c2.download_button("Graphviz DOT", dot_path.read_text(encoding="utf-8"),
                       file_name="process.dot")
    c3.download_button("Lucidchart CSV",
                       csv_path.read_text(encoding="utf-8"),
                       file_name="process_lucidchart.csv")
