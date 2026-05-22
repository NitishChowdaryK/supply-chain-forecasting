"""Generate ~2 years of daily demand for each finished-good SKU.

Demand = trend + weekly seasonality + yearly seasonality + price elasticity
        + promo lift + noise. Saved as a long-format CSV.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "synthetic"
RNG = np.random.default_rng(123)

START = "2024-01-01"
DAYS = 730


def _series_for_sku(sku_id: str, base: float, elasticity: float) -> pd.DataFrame:
    t = np.arange(DAYS)
    dates = pd.date_range(START, periods=DAYS, freq="D")

    trend = 0.05 * t
    weekly = 8 * np.sin(2 * np.pi * t / 7) + 4 * np.cos(2 * np.pi * t / 7)
    yearly = 20 * np.sin(2 * np.pi * t / 365.25 - 1.2)

    base_price = float(RNG.uniform(40, 250))
    price = base_price * (1 + 0.05 * np.sin(2 * np.pi * t / 90)
                          + RNG.normal(0, 0.02, DAYS))
    price = np.clip(price, base_price * 0.7, base_price * 1.3)

    promo = (RNG.random(DAYS) < 0.05).astype(int)
    promo_lift = promo * RNG.uniform(0.2, 0.6) * base

    price_effect = elasticity * (price / base_price - 1) * base

    noise = RNG.normal(0, base * 0.08, DAYS)

    demand = base + trend + weekly + yearly + price_effect + promo_lift + noise
    demand = np.clip(demand, 0, None).round().astype(int)

    return pd.DataFrame({
        "date": dates,
        "sku_id": sku_id,
        "demand_units": demand,
        "unit_price": price.round(2),
        "promo_flag": promo,
    })


def main() -> pd.DataFrame:
    skus = pd.read_csv(OUT / "skus.csv")
    fg = skus[skus.sku_type == "FG"]

    frames = []
    for _, row in fg.iterrows():
        base = float(RNG.uniform(40, 200))
        elasticity = float(RNG.uniform(-2.5, -0.6))
        frames.append(_series_for_sku(row.sku_id, base, elasticity))

    demand = pd.concat(frames, ignore_index=True)
    path = OUT / "demand.csv"
    demand.to_csv(path, index=False)
    print(f"Wrote {len(demand)} demand rows for {fg.shape[0]} SKUs -> {path}")
    return demand


if __name__ == "__main__":
    main()
