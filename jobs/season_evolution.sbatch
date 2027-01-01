#!/bin/bash
# Season evolution and El Nino / MJO figures (scripts/23_season_evolution.py).
# The first run reads every CHIRPS year; later runs use the cache.
# Submit from the repo folder:  sbatch jobs/season_evolution.sbatch

#SBATCH --job-name=ea_season
#SBATCH --qos=nf
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --output=season_evolution_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source env.sh
python3 scripts/23_season_evolution.py "$@"
