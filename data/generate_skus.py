"""Generate a SKU master table: finished goods, sub-assemblies, raw materials."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "synthetic"
OUT.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(42)

CATEGORIES = {
    "FG": ["Bicycle", "E-Scooter", "Skateboard", "Helmet", "Backpack"],
    "SA": ["Frame", "Wheelset", "Handlebar", "Brake-Assembly", "Battery-Pack",
           "Motor-Assembly", "Deck", "Shell", "Strap-Assembly", "Liner"],
    "RM": ["Aluminum-Tube", "Steel-Rod", "Rubber-Compound", "Plastic-Pellets",
           "Lithium-Cell", "Copper-Wire", "Foam-Block", "Textile-Roll",
           "Adhesive", "Paint", "Fastener-Pack", "Bearing"],
}

N_FG, N_SA, N_RM = 20, 50, 100


def _make(prefix: str, n: int, names: list[str]) -> pd.DataFrame:
    rows = []
    for i in range(1, n + 1):
        rows.append({
            "sku_id": f"SKU-{prefix}-{i:03d}",
            "sku_type": prefix,
            "product_name": f"{RNG.choice(names)}-{i:03d}",
            "category": RNG.choice(names),
            "unit_cost": round(float(RNG.uniform(
                {"FG": 80, "SA": 15, "RM": 1}[prefix],
                {"FG": 600, "SA": 120, "RM": 20}[prefix],
            )), 2),
            "lead_time_days": int(RNG.integers(
                {"FG": 5, "SA": 3, "RM": 2}[prefix],
                {"FG": 30, "SA": 21, "RM": 14}[prefix],
            )),
            "supplier_id": f"SUP-{int(RNG.integers(1, 15)):03d}",
            "uom": RNG.choice(["EA", "EA", "EA", "KG", "M"]),
        })
    return pd.DataFrame(rows)


def main() -> pd.DataFrame:
    fg = _make("FG", N_FG, CATEGORIES["FG"])
    sa = _make("SA", N_SA, CATEGORIES["SA"])
    rm = _make("RM", N_RM, CATEGORIES["RM"])
    skus = pd.concat([fg, sa, rm], ignore_index=True)
    path = OUT / "skus.csv"
    skus.to_csv(path, index=False)
    print(f"Wrote {len(skus)} SKUs -> {path}")
    return skus


if __name__ == "__main__":
    main()
