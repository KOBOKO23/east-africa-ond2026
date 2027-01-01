#!/bin/bash
#SBATCH --job-name=ea_season
#SBATCH --qos=nf
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/season_evolution_%j.log
source ./env.sh
python3 scripts/23_season_evolution.py "$@"
