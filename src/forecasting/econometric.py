"""Econometric demand model: log-log price-elasticity regression.

    log(demand) = a + b*log(price) + c*promo + d*dow + seasonal_terms + eps

`b` is the price elasticity of demand. Uses statsmodels OLS with HAC
(Newey-West) standard errors so SEs are robust to autocorrelation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm


@dataclass
class ElasticityResult:
    fitted: sm.regression.linear_model.RegressionResultsWrapper
    elasticity: float
    elasticity_ci: tuple[float, float]
    promo_lift_pct: float
    r2: float


def fit_elasticity(df: pd.DataFrame) -> ElasticityResult:
    """df columns: date, demand_units, unit_price, promo_flag"""
    d = df.copy()
    d = d[d.demand_units > 0]
    d["log_demand"] = np.log(d.demand_units)
    d["log_price"] = np.log(d.unit_price)
    d["dow"] = pd.to_datetime(d.date).dt.dayofweek
    d["doy"] = pd.to_datetime(d.date).dt.dayofyear

    d["sin_year"] = np.sin(2 * np.pi * d.doy / 365.25)
    d["cos_year"] = np.cos(2 * np.pi * d.doy / 365.25)
    d["sin_week"] = np.sin(2 * np.pi * d.dow / 7)
    d["cos_week"] = np.cos(2 * np.pi * d.dow / 7)

    X = d[["log_price", "promo_flag", "sin_year", "cos_year",
           "sin_week", "cos_week"]]
    X = sm.add_constant(X)
    y = d["log_demand"]

    model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 14})

    b = float(model.params["log_price"])
    ci = model.conf_int().loc["log_price"].tolist()
    promo_lift = float(np.exp(model.params["promo_flag"]) - 1)

    return ElasticityResult(
        fitted=model,
        elasticity=b,
        elasticity_ci=(float(ci[0]), float(ci[1])),
        promo_lift_pct=promo_lift,
        r2=float(model.rsquared),
    )


def summary_table(result: ElasticityResult) -> pd.DataFrame:
    m = result.fitted
    out = pd.DataFrame({
        "coef": m.params,
        "std_err": m.bse,
        "t": m.tvalues,
        "p": m.pvalues,
        "ci_low": m.conf_int().iloc[:, 0],
        "ci_high": m.conf_int().iloc[:, 1],
    })
    return out.round(4)
