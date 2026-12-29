"""
Diagnostic: are the per-sector topology files actually DIFFERENT from each other?

Why this exists: on the first real run, 8 of 11 sectors reported an identical
62.0-trading-day lead time for the 2008 GFC -- the same value the aggregate F3
model produced -- and every sector reported the same "1428 rows after date
alignment". That pattern is equally consistent with (a) genuine sector
topology that happens to alarm on the same date, and (b) every sector being fed
the same underlying Betti array. RQ5 is meaningless under (b), so this settles
it with data rather than assumption.

Run:  python -m tda.check_sector_topology
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

import config
from ml import ml_config
from ml.ml_config import GICS_SECTORS


def load_sector_betti(sector):
    path = Path(ml_config.sector_betti_file(sector))
    if not path.exists():
        return None
    data = np.load(path, allow_pickle=True)
    key = "betti" if "betti" in data.files else data.files[0]
    return data[key]


def main():
    print("=" * 70)
    print("Per-sector topology distinctness check")
    print("=" * 70)
    print(f"Looking in: {config.SECTORS_TDA_DIR}\n")

    arrays = {}
    for sector in GICS_SECTORS:
        arr = load_sector_betti(sector)
        if arr is None:
            print(f"  {sector:26s} MISSING")
            continue
        arrays[sector] = arr
        print(f"  {sector:26s} shape={arr.shape}  mean={arr.mean():.6f}  "
              f"std={arr.std():.6f}")

    if len(arrays) < 2:
        print("\nFewer than 2 sectors present -- nothing to compare.")
        return

    print("\nPairwise comparison (identical => RQ5 is not measuring sector "
          "differences at all):")
    identical_pairs, near_identical, distinct = [], [], []
    for a, b in itertools.combinations(sorted(arrays), 2):
        xa, xb = arrays[a], arrays[b]
        if xa.shape != xb.shape:
            distinct.append((a, b, "different shapes"))
            continue
        if np.array_equal(xa, xb):
            identical_pairs.append((a, b))
            continue
        # Correlation of the flattened arrays: ~1.0 means effectively the same
        # signal even if not bit-identical.
        corr = np.corrcoef(xa.ravel(), xb.ravel())[0, 1]
        if corr > 0.999:
            near_identical.append((a, b, corr))
        else:
            distinct.append((a, b, f"corr={corr:.4f}"))

    n_pairs = len(list(itertools.combinations(sorted(arrays), 2)))
    print(f"  bit-identical pairs : {len(identical_pairs)} / {n_pairs}")
    print(f"  near-identical (r>0.999): {len(near_identical)} / {n_pairs}")
    print(f"  genuinely distinct  : {len(distinct)} / {n_pairs}")

    for a, b in identical_pairs[:5]:
        print(f"    IDENTICAL: {a} == {b}")
    for a, b, c in near_identical[:5]:
        print(f"    NEAR-IDENTICAL: {a} ~ {b} ({c})")
    for a, b, c in distinct[:5]:
        print(f"    distinct: {a} vs {b} ({c})")

    print()
    if identical_pairs or near_identical:
        print("VERDICT: at least some sectors share the same topology array. "
              "Sector lead times are NOT independent per-sector measurements, "
              "and RQ5 cannot be answered from this data. Check that "
              "sector_builder built per-sector distance matrices from "
              "DIFFERENT ticker subsets, and that Stage 3 wrote one topology "
              "output per sector.")
    else:
        print("VERDICT: every sector's topology array is distinct. Identical "
              "lead times across sectors are then a genuine finding (sectors "
              "alarming on the same date), not a data-plumbing artefact.")

    # Also compare against the AGGREGATE equity topology -- if a sector equals
    # the whole-market array, it was never sector-specific to begin with.
    agg_path = Path(config.BETTI_CURVE_FILE)
    if agg_path.exists() and arrays:
        agg = np.load(agg_path, allow_pickle=True)
        agg_arr = agg["betti"] if "betti" in agg.files else agg[agg.files[0]]
        print(f"\nAggregate equity betti shape: {agg_arr.shape}")
        for sector, arr in arrays.items():
            if arr.shape == agg_arr.shape and np.array_equal(arr, agg_arr):
                print(f"  WARNING: {sector} is IDENTICAL to the aggregate "
                      f"equity topology -- it is not sector-specific.")


if __name__ == "__main__":
    main()
