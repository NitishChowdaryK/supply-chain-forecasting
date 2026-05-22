"""Economic Order Quantity."""
from __future__ import annotations

import math


def eoq(annual_demand: float, order_cost: float, holding_cost_per_unit: float) -> float:
    """EOQ = sqrt(2 * D * S / H)"""
    if holding_cost_per_unit <= 0:
        raise ValueError("holding_cost_per_unit must be > 0")
    if annual_demand < 0 or order_cost < 0:
        raise ValueError("annual_demand and order_cost must be >= 0")
    return float(math.sqrt(2 * annual_demand * order_cost / holding_cost_per_unit))


def annual_holding_cost(eoq_qty: float, holding_cost_per_unit: float) -> float:
    return float((eoq_qty / 2) * holding_cost_per_unit)


def annual_ordering_cost(annual_demand: float, eoq_qty: float, order_cost: float) -> float:
    if eoq_qty <= 0:
        return 0.0
    return float((annual_demand / eoq_qty) * order_cost)
