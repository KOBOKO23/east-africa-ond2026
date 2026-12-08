#!/usr/bin/env bash
# One-off checks before the big downloads. Prints what exists; changes nothing.
#  1. CHIRPS v3 README and daily folder listings on data.chc.ucsb.edu
#  2. Which 2026 months of ERA5 are final (expver=1) and which are preliminary (expver=5)
# Run on Atos:  source env.sh && bash scripts/probe_sources.sh > probe.txt 2>&1

BASE=https://data.chc.ucsb.edu/products/CHIRPS/v3.0

echo "=== CHIRPS v3 README (first 120 lines) ==="
curl -s --max-time 60 "$BASE/README-CHIRPSv3.0.txt" | head -120

list() {
  echo
  echo "=== listing: $1 ==="
  curl -s --max-time 60 "$1/" | grep -o 'href="[^"?]*"' | sed 's/href="//; s/"$//' | grep -v '^/' | tail -40
}
list "$BASE"
list "$BASE/daily"
for sub in final prelim; do
  list "$BASE/daily/$sub"
  for v in rnl sat; do
    list "$BASE/daily/$sub/$v"
    list "$BASE/daily/$sub/$v/netcdf"
  done
done

echo
echo "=== ERA5 2026 availability (one field, one time, per month) ==="
cd "${EA_WORK:-/tmp}" || exit 1
for m in 08 09 10 11 12; do
  for e in 1 5; do
    rm -f probe_era5.grib
    mars <<REQ > probe_mars.log 2>&1
retrieve, class=ea, expver=$e, stream=oper, type=an, levtype=sfc, param=137.128,
  date=2026-$m-01, time=00:00, grid=1/1, area=5/35/-5/45, target="probe_era5.grib"
REQ
    if [ -s probe_era5.grib ]; then r=present; else r=missing; fi
    echo "2026-$m-01 expver=$e : $r"
  done
done
rm -f probe_era5.grib probe_mars.log
