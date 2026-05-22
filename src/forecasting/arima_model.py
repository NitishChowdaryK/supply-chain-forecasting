"""ARIMA / SARIMA wrapper around statsmodels."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX


@dataclass
class ARIMAResult:
    fitted: object
    train_index: pd.DatetimeIndex
    order: tuple[int, int, int]
    seasonal_order: tuple[int, int, int, int]


def fit_sarima(
    series: pd.Series,
    order: tuple[int, int, int] = (1, 1, 1),
    seasonal_order: tuple[int, int, int, int] = (1, 0, 1, 7),
) -> ARIMAResult:
    """Fit SARIMAX. Series must be indexed by date and sorted ascending."""
    if not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("series must have a DatetimeIndex")
    model = SARIMAX(
        series.astype(float),
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False)
    return ARIMAResult(fitted=fitted, train_index=series.index,
                       order=order, seasonal_order=seasonal_order)


def forecast(result: ARIMAResult, steps: int) -> pd.DataFrame:
    pred = result.fitted.get_forecast(steps=steps)
    mean = pred.predicted_mean
    ci = pred.conf_int(alpha=0.05)
    future_dates = pd.date_range(
        start=result.train_index[-1] + pd.Timedelta(days=1),
        periods=steps, freq="D",
    )
    df = pd.DataFrame({
        "date": future_dates,
        "yhat": np.clip(mean.values, 0, None),
        "yhat_lower": np.clip(ci.iloc[:, 0].values, 0, None),
        "yhat_upper": np.clip(ci.iloc[:, 1].values, 0, None),
    })
    return df
