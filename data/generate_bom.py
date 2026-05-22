"""Generate a multi-level Bill of Materials (FG -> SA -> RM)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "synthetic"
RNG = np.random.default_rng(7)


def build_bom(skus: pd.DataFrame) -> pd.DataFrame:
    fg = skus[skus.sku_type == "FG"].sku_id.tolist()
    sa = skus[skus.sku_type == "SA"].sku_id.tolist()
    rm = skus[skus.sku_type == "RM"].sku_id.tolist()

    rows: list[dict] = []

    for parent in fg:
        n_children = int(RNG.integers(2, 5))
        children = RNG.choice(sa, size=n_children, replace=False)
        for child in children:
            rows.append({
                "parent_sku": parent,
                "child_sku": child,
                "qty_per_parent": int(RNG.integers(1, 4)),
                "level": 1,
            })

    for parent in sa:
        n_children = int(RNG.integers(2, 6))
        children = RNG.choice(rm, size=n_children, replace=False)
        for child in children:
            rows.append({
                "parent_sku": parent,
                "child_sku": child,
                "qty_per_parent": int(RNG.integers(1, 25)),
                "level": 2,
            })

    return pd.DataFrame(rows)


def explode_to_rm(bom: pd.DataFrame, fg_sku: str) -> pd.DataFrame:
    """Walk a FG SKU all the way down to raw materials with cumulative qty."""
    out: list[dict] = []
    stack = [(fg_sku, 1, 0)]
    while stack:
        sku, qty, depth = stack.pop()
        children = bom[bom.parent_sku == sku]
        if children.empty:
            out.append({"root": fg_sku, "rm_sku": sku, "qty": qty, "depth": depth})
            continue
        for _, r in children.iterrows():
            stack.append((r.child_sku, qty * int(r.qty_per_parent), depth + 1))
    return pd.DataFrame(out)


def main() -> pd.DataFrame:
    skus = pd.read_csv(OUT / "skus.csv")
    bom = build_bom(skus)
    bom_path = OUT / "bom.csv"
    bom.to_csv(bom_path, index=False)
    print(f"Wrote {len(bom)} BOM rows -> {bom_path}")

    fg_ids = skus[skus.sku_type == "FG"].sku_id.tolist()
    exploded = pd.concat([explode_to_rm(bom, fg) for fg in fg_ids], ignore_index=True)
    rollup = (exploded.groupby(["root", "rm_sku"], as_index=False)["qty"]
              .sum()
              .rename(columns={"root": "finished_good", "qty": "total_rm_qty"}))
    rollup_path = OUT / "bom_exploded.csv"
    rollup.to_csv(rollup_path, index=False)
    print(f"Wrote {len(rollup)} exploded BOM rows -> {rollup_path}")
    return bom


if __name__ == "__main__":
    main()
