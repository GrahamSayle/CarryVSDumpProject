#!/usr/bin/env bash
# Rebuild every table and figure from the raw Big Data Cup files.
# Usage: bash code/run_all.sh <raw_data_dir> <out_dir>
# If <out_dir>/xg_bdc_predictions.csv exists (from xg_features.py + xg_train.py, which need the
# MoneyPuck files), the entries also get xG outcomes and analyze_xg.py (~5 min) and
# analyze_extended.py (main vs extended covariates, shots and xG; ~10 min on 2 cores) run.
# Last, the shot pipeline is rerun with 10 s and 30 s outcome windows (~8 min) into
# <out_dir>/window_10 and <out_dir>/window_30, and windows_table.py writes window_sensitivity.csv.
set -euo pipefail
RAW=${1:-data/raw}; OUT=${2:-out}; HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
XG="$OUT/xg_bdc_predictions.csv"
if [ -f "$XG" ]; then
  python "$HERE/build_entries.py" "$RAW" "$OUT/entries.csv" 20 "$XG"
else
  python "$HERE/build_entries.py" "$RAW" "$OUT/entries.csv" 20
fi
if [ -f "$XG" ]; then
  python "$HERE/failed_carries.py" "$RAW" "$OUT/failed_carries.csv" 10 20 "$XG"
else
  python "$HERE/failed_carries.py" "$RAW" "$OUT/failed_carries.csv" 10 20
fi
python "$HERE/analyze.py"         "$OUT/entries.csv" "$OUT" 1000
python "$HERE/analyze_final.py"   "$OUT/entries.csv" "$OUT/failed_carries.csv" "$OUT" 1000
python "$HERE/subsets.py"         "$OUT/entries.csv" "$OUT" 1000   # fresh vs tired legs (~2 min)
if [ -f "$XG" ]; then
  python "$HERE/analyze_xg.py"    "$OUT/entries.csv" "$OUT/failed_carries.csv" "$OUT" 1000
  python "$HERE/analyze_extended.py" "$OUT/entries.csv" "$OUT" 1000
fi

# Outcome-window sensitivity (shot attempts only): same pipeline, 10 s and 30 s windows
for W in 10 30; do
  WOUT="$OUT/window_$W"
  mkdir -p "$WOUT"
  python "$HERE/build_entries.py"  "$RAW" "$WOUT/entries.csv" "$W"
  python "$HERE/failed_carries.py" "$RAW" "$WOUT/failed_carries.csv" 10 "$W"
  python "$HERE/analyze.py"        "$WOUT/entries.csv" "$WOUT" 1000
  python "$HERE/analyze_final.py"  "$WOUT/entries.csv" "$WOUT/failed_carries.csv" "$WOUT" 1000
done
python "$HERE/windows_table.py" "$OUT" 20
