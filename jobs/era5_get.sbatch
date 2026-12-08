#!/bin/bash
# Retrieve ERA5 from MARS, one request file per array task.
# Make the requests first:  python3 scripts/02_era5_requests.py
# Then submit with the array size it prints, for example:
#   sbatch --array=1-108%8 jobs/era5_get.sbatch
# (%8 keeps at most 8 retrievals running at once, which is kind to MARS.)

#SBATCH --job-name=era5_get
#SBATCH --qos=nf
#SBATCH --time=06:00:00
#SBATCH --mem=4G
#SBATCH --output=era5_get_%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source env.sh

REQDIR="$EA_WORK/mars/requests"
REQ=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$REQDIR/tasks.txt")
[ -n "$REQ" ] || { echo "No request for task ${SLURM_ARRAY_TASK_ID}"; exit 0; }

echo "Task ${SLURM_ARRAY_TASK_ID}: $REQ"
cd "$EA_WORK/mars"
mars "$REQ"
echo "Finished $(basename "$REQ")"
