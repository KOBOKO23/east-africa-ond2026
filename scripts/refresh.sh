#!/usr/bin/env bash
# Rerun every step that has data, in order. Use after each new download.
# Steps with nothing new skip themselves, so this is safe to run often.
#   source env.sh && bash scripts/refresh.sh
# Pressure level conversion is left to the batch job (sbatch jobs/era5_daily.sbatch).

set -uo pipefail
cd "$(dirname "$0")/.."

echo "== status =="
python3 scripts/status.py
echo
echo "== KMD summary ==";              python3 scripts/01_kmd_summary.py --top 5
echo; echo "== ERA5 daily (tp, sl) =="; python3 scripts/04_era5_daily.py --groups tp sl
echo; echo "== climatology ==";        python3 scripts/05_climatology.py
echo; echo "== station versus grid =="; python3 scripts/06_station_vs_grid.py
echo; echo "== monthly maps ==";       python3 scripts/07_maps_monthly.py
