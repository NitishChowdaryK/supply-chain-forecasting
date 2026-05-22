"""Reorder point and target stock-level helpers."""
from __future__ import annotations


def reorder_point(avg_daily_demand: float, lead_time_days: float,
                  safety_stock_units: float) -> float:
    """ROP = mu_d * L + SS"""
    return float(avg_daily_demand * lead_time_days + safety_stock_units)


def target_stock_level(rop: float, eoq_qty: float) -> float:
    """Order-up-to level for a (s, S) policy."""
    return float(rop + eoq_qty)
