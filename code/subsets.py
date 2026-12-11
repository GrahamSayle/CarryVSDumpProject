"""Fresh-legs / tired-legs check: is the gap driven by dumps made to change lines?

Splits entries at the median of `shift_time` (the entering skaters' mean time on the ice,
measured *before* the entry, so the split does not condition on anything the choice affects)
and reruns the analyze.py pipeline (cross-fitted propensity, trimming, interacted regression)
with a whole-game bootstrap in each half.

Usage: python code/subsets.py <entries_csv> <out_dir> [n_boot]
Writes <out_dir>/subsets.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import cluster_bootstrap, pipeline  # noqa: E402


def main(entries_csv, out_dir, B=1000):
    df = pd.read_csv(entries_csv)
    df["orig_game"] = df["game"]
    cut = float(df["shift_time"].median())
    subsets = {
        "All entries": df,
        f"Fresh legs (shift_time < {cut:.1f} s)": df[df.shift_time < cut],
        f"Tired legs (shift_time >= {cut:.1f} s)": df[df.shift_time >= cut],
    }
    rows = []
    for name, sub in subsets.items():
        sub = sub.reset_index(drop=True)
        pt = pipeline(sub, seed=0)
        boot = cluster_bootstrap(sub, B)
        rows.append(dict(
            subset=name, n_entries=len(sub), n_carried=int(sub.carry.sum()),
            mean_carried=sub.loc[sub.carry == 1, "y"].mean(), mean_dumped=sub.loc[sub.carry == 0, "y"].mean(),
            raw_gap=pt["raw_all"], raw_ci_low=np.percentile(boot.raw_all, 2.5),
            raw_ci_high=np.percentile(boot.raw_all, 97.5),
            lin_ate=pt["lin_ate"], lin_ci_low=np.percentile(boot.lin_ate, 2.5),
            lin_ci_high=np.percentile(boot.lin_ate, 97.5),
            n_trimmed=pt["n_trimmed"], n_boot_ok=len(boot), shift_time_cut=cut))
    out = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    out.to_csv(f"{out_dir}/subsets.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1000)
