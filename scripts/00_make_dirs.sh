#!/usr/bin/env bash
# Create the data folders and the data/ links inside the repo.
# Run once per machine after:  source env.sh
# Safe to re-run.

set -euo pipefail
: "${EA_DATA:?run 'source env.sh' first}"
: "${EA_WORK:?run 'source env.sh' first}"

mkdir -p "$EA_DATA"/raw/{kmd,chirps,tamsat,imerg,era5/pl,era5/sl,era5/tp,olr,indices,ecmwf_fc}
mkdir -p "$EA_DATA"/processed/{rainfall,temperature,circulation,moisture,climatology,verification}
mkdir -p "$EA_WORK"/{mars,logs,tmp}

cd "$(dirname "$0")/.."
mkdir -p data
[ -e data/raw ]       || ln -s "$EA_DATA/raw"       data/raw
[ -e data/processed ] || ln -s "$EA_DATA/processed" data/processed
[ -e data/work ]      || ln -s "$EA_WORK"           data/work

echo "Data folders ready under $EA_DATA"
echo "Next: copy kmd_daily_2026.csv into $EA_DATA/raw/kmd/"
