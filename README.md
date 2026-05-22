# Supply Chain Analytics & Demand Forecasting

End-to-end supply chain analytics on synthetic data: SKU master, multi-level
bill of materials (BOM), 2 years of daily demand, three forecasting models
(ARIMA, Prophet, econometric price-elasticity regression), inventory
optimization (safety stock, reorder point, EOQ), and a Streamlit dashboard
with exportable process maps (Mermaid / Graphviz / Lucidchart-CSV).

## Quickstart

```powershell
# 1. Create venv and install
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Generate synthetic data
python -m data.generate_skus
python -m data.generate_bom
python -m data.generate_demand

![alt text](image.png)
# 3. Run the dashboard
streamlit run app/streamlit_app.py
```

If Prophet fails to install on Windows, ARIMA and the econometric model
still work — the dashboard handles a missing Prophet gracefully.

![alt text](image-1.png)
![alt text](image-2.png)

## What's in here

| Area | Module | Notes |
|------|--------|-------|
| SKU master | `data/generate_skus.py` | 20 finished goods, 50 sub-assemblies, 100 raw materials |
| Multi-level BOM | `data/generate_bom.py` | 3-level tree (FG → SA → RM) |
| Demand | `data/generate_demand.py` | 730 days, trend + weekly + yearly seasonality + price + promo + noise |
| Forecasting | `src/forecasting/` | ARIMA, Prophet (with regressors), econometric OLS price-elasticity |
| Inventory opt | `src/inventory/` | Safety stock (service-level / normal-Z), ROP, EOQ |
| Process maps | `src/process_maps/` | networkx graph → Mermaid / DOT / Lucidchart CSV |
| Dashboard | `app/streamlit_app.py` | 4 tabs: Data, Forecast, Inventory, Process Map |

![alt text](image-3.png)
![alt text](image-4.png)

Process Map 
![alt text](image-5.png)
## Tech

Python 3.10+, pandas, numpy, statsmodels, prophet (optional),
scikit-learn, scipy, streamlit, networkx, plotly, matplotlib.
