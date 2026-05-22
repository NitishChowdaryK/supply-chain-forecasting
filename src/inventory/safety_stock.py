"""Service-level safety stock (normal-Z approximation)."""
from __future__ import annotations

import math

from scipy.stats import norm


def z_for_service_level(service_level: float) -> float:
    if not 0 < service_level < 1:
        raise ValueError("service_level must be in (0, 1)")
    return float(norm.ppf(service_level))


def safety_stock(service_level: float, demand_std_daily: float,
                 lead_time_days: float, lead_time_std_days: float = 0.0,
                 avg_daily_demand: float = 0.0) -> float:
    """Safety stock with combined demand + lead-time variability.

    SS = Z * sqrt(L * sigma_d^2 + mu_d^2 * sigma_L^2)
    """
    z = z_for_service_level(service_level)
    var = (lead_time_days * demand_std_daily ** 2
           + (avg_daily_demand ** 2) * (lead_time_std_days ** 2))
    return float(z * math.sqrt(max(var, 0.0)))
