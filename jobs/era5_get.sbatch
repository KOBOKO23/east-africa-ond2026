#!/bin/bash
# Retrieve ERA5 from MARS. Make the requests first:  python3 scripts/02_era5_requests.py
# Submit from the repo folder:  sbatch jobs/era5_get.sbatch
# Another task list:            sbatch --export=ALL,TASKS=tasks_sstm.txt jobs/era5_get.sbatch
#
# The job submit limit on Atos does not allow one array task per request, so 8 tasks
# share the work: task k takes requests k, k+8, k+16, ... and runs them one after another.
# A request whose GRIB is already on disk is skipped, and a failed request does not stop
# the rest, so the job can simply be submitted again to fill gaps.

#SBATCH --job-name=era5_get
#SBATCH --qos=nf
#SBATCH --array=1-8
#SBATCH --time=36:00:00
#SBATCH --mem=4G
#SBATCH --output=era5_get_%A_%a.out

set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
source env.sh

LIST="$EA_WORK/mars/requests/${TASKS:-tasks.txt}"   # sbatch --export=ALL,TASKS=<list> to pick another list
N=${SLURM_ARRAY_TASK_COUNT:-8}
K=${SLURM_ARRAY_TASK_ID:-1}
cd "$EA_WORK/mars"

i=0; done_n=0; skip_n=0; fail_n=0
while read -r REQ; do
    i=$((i + 1))
    [ $(( (i - 1) % N )) -eq $((K - 1)) ] || continue
    TARGET=$(sed -n 's/.*target="\(.*\)".*/\1/p' "$REQ")
    if [ -s "$TARGET" ]; then skip_n=$((skip_n + 1)); continue; fi
    echo "$(date +%H:%M) start $(basename "$REQ")"
    if mars "$REQ" > "$(basename "$REQ" .req).log" 2>&1 && [ -s "$TARGET" ]; then
        done_n=$((done_n + 1)); echo "$(date +%H:%M) done  $(basename "$TARGET")"
        rm -f "$(basename "$REQ" .req).log"
    else
        fail_n=$((fail_n + 1)); echo "$(date +%H:%M) FAILED $(basename "$REQ")  (see $EA_WORK/mars/$(basename "$REQ" .req).log)"
        rm -f "$TARGET"
    fi
done < "$LIST"
echo "task $K finished: $done_n retrieved, $skip_n already present, $fail_n failed"
