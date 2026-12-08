"""ERA5 GRIB to daily netCDF, one file per group and year.

Input : $EA_DATA/raw/era5/{pl,sl,tp}/era5_<group>_<dates>_e<expver>.grib
Output: $EA_DATA/processed/circulation/era5_pl_daily_<year>.nc   (u, v, q, w, z daily means)
        $EA_DATA/processed/moisture/era5_sl_daily_<year>.nc      (TCWV, moisture flux, MSLP, SST)
        $EA_DATA/processed/rainfall/era5_tp_daily_<year>.nc      (tp_utc, tp_kmd daily totals)

A year is rebuilt only when one of its GRIB files is newer than its netCDF, so the
script can be rerun after every new download. Pressure levels need several GB of
memory per year; run it as a job:  sbatch jobs/era5_daily.sbatch

Run:  source env.sh && python3 scripts/04_era5_daily.py [--groups tp] [--years 2026]
"""

from __future__ import annotations

import argparse
import re

from ea_ond2026 import config, era5

OUT = {"pl": ("circulation", era5.analysis_daily),
       "sl": ("moisture", era5.analysis_daily),
       "tp": ("rainfall", era5.precip_daily)}


def main() -> None:
    cfg = config.load()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--groups", nargs="+", default=["tp", "sl", "pl"])
    ap.add_argument("--years", nargs="+", type=int)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    for group in args.groups:
        folder = config.path(cfg, "raw", "era5", group)
        sub, func = OUT[group]
        outdir = config.path(cfg, "processed", sub)
        outdir.mkdir(parents=True, exist_ok=True)
        years = args.years or sorted({int(m.group(1)) for p in folder.glob("*.grib")
                                      if (m := re.search(r"_(\d{4})\d{4}_", p.name))})
        for year in years:
            files = era5.files_for_year(folder, group, year)
            if not files:
                continue
            target = outdir / f"era5_{group}_daily_{year}.nc"
            newest = max(f.stat().st_mtime for f in files)
            if target.exists() and target.stat().st_mtime > newest and not args.force:
                continue
            ds = func(files)
            enc = {v: {"zlib": True, "complevel": 4, "dtype": "float32"} for v in ds.data_vars}
            ds.to_netcdf(target, encoding=enc)
            t = ds["time"].values
            print(f"{group} {year}: {len(files)} file(s) -> {target.name} "
                  f"({str(t[0])[:10]} to {str(t[-1])[:10]}, {list(ds.data_vars)})")


if __name__ == "__main__":
    main()
