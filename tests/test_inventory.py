import math

import pytest

from src.inventory.eoq import (annual_holding_cost, annual_ordering_cost, eoq)
from src.inventory.reorder_point import reorder_point, target_stock_level
from src.inventory.safety_stock import safety_stock, z_for_service_level


def test_z_known_values():
    assert abs(z_for_service_level(0.95) - 1.6449) < 1e-3
    assert abs(z_for_service_level(0.5)) < 1e-6


def test_safety_stock_zero_variability():
    assert safety_stock(0.95, 0.0, 7.0) == 0.0


def test_safety_stock_positive():
    ss = safety_stock(0.95, 10.0, 7.0)
    assert ss > 0


def test_reorder_point_formula():
    assert reorder_point(50, 7, 30) == 50 * 7 + 30


def test_target_stock_level():
    assert target_stock_level(380, 200) == 580


def test_eoq_known():
    # D=1000, S=10, H=2.5  -> EOQ = sqrt(8000) ~ 89.44
    assert abs(eoq(1000, 10, 2.5) - math.sqrt(8000)) < 1e-6


def test_eoq_rejects_bad_inputs():
    with pytest.raises(ValueError):
        eoq(1000, 10, 0)
    with pytest.raises(ValueError):
        eoq(-1, 10, 1)


def test_cost_relationships():
    q = eoq(10_000, 50, 4)
    holding = annual_holding_cost(q, 4)
    ordering = annual_ordering_cost(10_000, q, 50)
    # At EOQ, ordering cost equals holding cost (classic property)
    assert abs(holding - ordering) < 1e-3
