"""Outcome-window sensitivity: the main estimates side by side for each shot-counting window.

run_all.sh runs the shot pipeline (build_entries.py, failed_carries.py, analyze.py,
analyze_final.py) once with the main 20 s window into <out_dir>, and again with 10 s and 30 s
windows into <out_dir>/window_10 and <out_dir>/window_30. This script reads the summaries those
runs wrote and puts them in one table. Every interval is the 95% whole-game bootstrap interval
from the run itself (1,000 resamples). The placebo uses the same window, before the entry.

Usage: python windows_table.py <out_dir> [main_window_seconds]
Output: <out_dir>/window_sensitivity.csv (one row per window)
"""
import glob
import json
import os
import re
import sys

import pandas as pd


def window_row(folder, window):
    """Main estimates of one run, read from its summary.json and summary_final.json."""
    with open(os.path.join(folder, "summary.json")) as f:
        m = json.load(f)
    with open(os.path.join(folder, "summary_final.json")) as f:
        fin = json.load(f)
    row = dict(window_s=window, mean_carry=m["mean_y_carry"], mean_dump=m["mean_y_dump"])
    estimates = {
        "ratio": (m["point"]["ratio_all"], m["ci"]["ratio_all"]),
        "raw_gap": (m["point"]["raw_all"], m["ci"]["raw_all"]),
        "lin_ate": (m["point"]["lin_ate"], m["ci"]["lin_ate"]),
        "dml_ate": (fin["dml"]["theta"], fin["dml"]["ci"]),
        "placebo": (m["placebo_lin_ate"], m["placebo_ci"]),
        "break_even": (fin["break_even_success_rate"]["adjusted_dml"],
                       fin["break_even_success_rate"]["adjusted_dml_ci"]),
    }
    for name, (value, (lo, hi)) in estimates.items():
        row.update({name: value, f"{name}_lo": lo, f"{name}_hi": hi})
    row["rv"] = fin["sensitivity"]["rv"]
    return row


def main(out_dir, main_window=20):
    runs = {main_window: out_dir}
    for folder in glob.glob(os.path.join(out_dir, "window_*")):
        match = re.fullmatch(r"window_(\d+)", os.path.basename(folder))
        if match:
            runs[int(match.group(1))] = folder
    tbl = pd.DataFrame([window_row(runs[w], w) for w in sorted(runs)])
    tbl.to_csv(os.path.join(out_dir, "window_sensitivity.csv"), index=False)

    show = pd.DataFrame({"window": [f"{w} s" + (" (main)" if w == main_window else "") for w in tbl.window_s],
                         "carry": tbl.mean_carry.round(2), "dump": tbl.mean_dump.round(2)})
    for name in ("ratio", "raw_gap", "lin_ate", "dml_ate", "placebo", "break_even"):
        show[name] = [f"{v:.2f} [{lo:.2f}, {hi:.2f}]"
                      for v, lo, hi in zip(tbl[name], tbl[f"{name}_lo"], tbl[f"{name}_hi"])]
    show["rv"] = tbl.rv.round(2)
    print(show.to_string(index=False))
    print(f"-> {os.path.join(out_dir, 'window_sensitivity.csv')}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20)
