"""
Check chunkprop output against mcquant output for every run in a results dir.

For each CSV in the mcquant run, the same-named CSV in each chunkprop run is
aligned on CellID and every shared column is compared. Tolerances follow
chunkprop's rounding: centroids to 2 decimals, everything else to 4
(plus float noise). Exit code 1 if any comparison fails.

    pixi run -e bench python bench/compare.py bench-results/LSP69044
"""

import pathlib
import sys

import numpy as np
import pandas as pd

ATOL_CENTROID = 0.006  # rounded to 2 decimals
ATOL_DEFAULT = 1e-4  # rounded to 4 decimals


def compare(ref: pd.DataFrame, got: pd.DataFrame) -> list[str]:
    problems = []
    ref, got = ref.set_index("CellID"), got.set_index("CellID")
    if not ref.index.equals(got.index):
        only_ref = len(ref.index.difference(got.index))
        only_got = len(got.index.difference(ref.index))
        problems.append(
            f"CellIDs differ: {only_ref} only in mcquant, {only_got} only in chunkprop"
        )
        common = ref.index.intersection(got.index)
        ref, got = ref.loc[common], got.loc[common]
    missing = [c for c in ref.columns if c not in got.columns]
    if set(missing) - {"column_centroid", "row_centroid"}:
        problems.append(f"columns missing in chunkprop: {missing}")
    for col in (c for c in ref.columns if c in got.columns):
        atol = ATOL_CENTROID if col.endswith("_centroid") else ATOL_DEFAULT
        r, g = ref[col].to_numpy(float), got[col].to_numpy(float)
        bad = ~np.isclose(g, r, rtol=0, atol=atol, equal_nan=True)
        if bad.any():
            worst = np.nanmax(np.abs(g - r))
            problems.append(
                f"{col}: {bad.sum()}/{len(r)} cells off, max |diff| {worst:.4g}"
            )
    return problems


def main(results_dir: str) -> int:
    root = pathlib.Path(results_dir)
    ref_dirs = sorted(root.glob("mcquant-*"))
    if not ref_dirs:
        sys.exit(f"no mcquant run in {root}")
    ref_dir = ref_dirs[0]
    failed = False
    for ref_csv in sorted(p for p in ref_dir.glob("*.csv") if p.name != "timeline.csv"):
        ref = pd.read_csv(ref_csv)
        print(f"{ref_csv.name}: {len(ref)} cells, {ref.shape[1]} columns (mcquant)")
        for run_dir in sorted(root.glob("chunkprop-*")):
            got_csv = run_dir / ref_csv.name
            if not got_csv.exists():
                print(f"  {run_dir.name}: MISSING {got_csv.name}")
                failed = True
                continue
            problems = compare(ref, pd.read_csv(got_csv))
            print(f"  {run_dir.name}: {'OK' if not problems else 'MISMATCH'}")
            for p in problems:
                print(f"      {p}")
            failed |= bool(problems)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
