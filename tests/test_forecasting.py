import numpy as np
import pandas as pd

from src.forecasting import econometric, evaluate


def test_mape_basic():
    y = np.array([100.0, 200.0, 300.0])
    yhat = np.array([110.0, 190.0, 330.0])
    assert abs(evaluate.mape(y, yhat) - ((10/100 + 10/200 + 30/300) * 100 / 3)) < 1e-6


def test_metrics_finite():
    y = np.array([10.0, 20.0, 30.0, 40.0])
    yhat = np.array([12.0, 18.0, 33.0, 38.0])
    m = evaluate.metrics(y, yhat)
    assert all(np.isfinite(list(m.values())))


def test_train_test_split_lengths():
    df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=100),
                       "demand_units": np.arange(100)})
    train, test = evaluate.train_test_split_ts(df, horizon=14)
    assert len(train) == 86
    assert len(test) == 14


def test_elasticity_recovers_sign():
    rng = np.random.default_rng(0)
    n = 365
    dates = pd.date_range("2024-01-01", periods=n)
    price = rng.uniform(80, 120, n)
    # True elasticity ~ -1.5
    log_d = 6 - 1.5 * np.log(price) + rng.normal(0, 0.05, n)
    demand = np.exp(log_d).round().astype(int).clip(min=1)
    df = pd.DataFrame({"date": dates, "demand_units": demand,
                       "unit_price": price, "promo_flag": 0})
    res = econometric.fit_elasticity(df)
    assert res.elasticity < 0
    assert res.elasticity_ci[0] < -1.0 < res.elasticity_ci[1] or res.elasticity < -1.0
