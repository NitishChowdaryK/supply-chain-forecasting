"""Prophet wrapper with price + promo regressors. Prophet is optional."""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except Exception:
    PROPHET_AVAILABLE = False


def fit_prophet(df: pd.DataFrame):
    """df columns: date, demand_units, unit_price, promo_flag"""
    if not PROPHET_AVAILABLE:
        raise RuntimeError("Prophet not installed. `pip install prophet`.")
    m = Prophet(weekly_seasonality=True, yearly_seasonality=True,
                daily_seasonality=False)
    m.add_regressor("unit_price")
    m.add_regressor("promo_flag")
    train = df.rename(columns={"date": "ds", "demand_units": "y"})[
        ["ds", "y", "unit_price", "promo_flag"]
    ]
    m.fit(train)
    return m


def forecast_prophet(model, future_price: float, future_promo_rate: float,
                     steps: int, last_date: pd.Timestamp) -> pd.DataFrame:
    future = pd.DataFrame({
        "ds": pd.date_range(last_date + pd.Timedelta(days=1),
                            periods=steps, freq="D"),
        "unit_price": future_price,
        "promo_flag": (np.random.default_rng(0).random(steps)
                       < future_promo_rate).astype(int),
    })
    fc = model.predict(future)
    return (fc[["ds", "yhat", "yhat_lower", "yhat_upper"]]
            .rename(columns={"ds": "date"})
            .assign(yhat=lambda d: d.yhat.clip(lower=0),
                    yhat_lower=lambda d: d.yhat_lower.clip(lower=0),
                    yhat_upper=lambda d: d.yhat_upper.clip(lower=0)))
