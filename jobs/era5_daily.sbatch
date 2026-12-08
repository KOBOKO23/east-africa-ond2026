#!/bin/bash
# Convert all retrieved ERA5 GRIB to daily netCDF (scripts/04_era5_daily.py).
# Submit from the repo folder:  sbatch jobs/era5_daily.sbatch

#SBATCH --job-name=era5_daily
#SBATCH --qos=nf
#SBATCH --time=04:00:00
#SBATCH --mem=24G
#SBATCH --output=era5_daily_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source env.sh
python3 scripts/04_era5_daily.py "$@"
