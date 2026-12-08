"""1991 to 2020 climatologies for every gridded dataset present.

Rainfall (CHIRPS v3, TAMSAT v3.1, IMERG V07 Late, ERA5 tp_utc), all on the 0.25 deg grid:
  monthly and pentad statistics: mean, standard deviation, tercile limits
  main baseline 1991 to 2020:
    -> $EA_DATA/processed/climatology/<name>_monthly_stats.nc, <name>_pentad_stats.nc
  sensitivity baseline 2001 to 2020 (every product; the only one for IMERG,
  whose record starts in 2000):
    -> <name>_monthly_stats_2001-2020.nc, <name>_pentad_stats_2001-2020.nc
ERA5 analysis fields (pressure levels, single levels):
  smoothed day of year mean for daily anomalies
  -> $EA_DATA/processed/climatology/era5_<group>_dailyclim.nc

A climatology is built only when all 30 baseline years are on disk, and rebuilt
with --force. The baseline never changes, so this normally runs once per dataset.

Run:  source env.sh && python3 scripts/05_climatology.py [--only chirps]
"""

from __future__ import annotations

import argparse
import re

import xarray as xr

from ea_ond2026 import clim, config, regrid

SENSITIVITY = (2001, 2020)


def open_years(files):
    parts = [xr.open_dataset(f) for f in files]
    return xr.concat(parts, dim="time").sortby("time")


def open_rain_years(files, var, domain) -> xr.DataArray:
    """Each year on the 0.25 deg grid as it is read, so a 0.1 deg record never sits in memory whole."""
    parts = []
    for f in files:
        with xr.open_dataset(f) as ds:
            parts.append(regrid.to_p25(rain_var(ds, var).load().astype("float32"), domain).astype("float32"))
    return xr.concat(parts, dim="time").sortby("time")


def rain_var(ds: xr.Dataset, prefer: str | None = None) -> xr.DataArray:
    if prefer and prefer in ds:
        return ds[prefer]
    return ds[list(ds.data_vars)[0]]


def year_of(path) -> int | None:
    m = re.findall(r"(?<!\d)((?:19|20)\d{2})(?!\d)", path.stem)
    return int(m[-1]) if m else None


def baseline_files(folder, pattern, start, end):
    """Files for the baseline years and the list of baseline years still missing."""
    files = {year_of(f): f for f in sorted(folder.glob(pattern))}
    keep = [files[y] for y in range(start, end + 1) if y in files]
    missing = [y for y in range(start, end + 1) if y not in files]
    return keep, missing


def main() -> None:
    cfg = config.load()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="+", choices=["chirps", "tamsat", "imerg", "era5_tp", "era5_sl", "era5_pl"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    c0, c1 = cfg["climatology"]["start"], cfg["climatology"]["end"]
    outdir = config.path(cfg, "processed", "climatology")
    outdir.mkdir(parents=True, exist_ok=True)

    rain_sets = {
        "chirps": (config.path(cfg, "raw", "chirps"), "chirps3_final_*_ea.nc", None, True),
        "tamsat": (config.path(cfg, "raw", "tamsat"), "tamsat31_p25_*_ea.nc", "precip", True),
        "imerg": (config.path(cfg, "raw", "imerg"), "imerg_late_v07_*_ea.nc", "precip", False),
        "era5_tp": (config.path(cfg, "processed", "rainfall"), "era5_tp_daily_*.nc", "tp_utc", True),
    }
    for name, (folder, pattern, var, full_baseline) in rain_sets.items():
        if args.only and name not in args.only:
            continue
        periods = ([(c0, c1, "")] if full_baseline else []) + [(*SENSITIVITY, "_%d-%d" % SENSITIVITY)]
        for b0, b1, tag in periods:
            mon_out = outdir / f"{name}_monthly_stats{tag}.nc"
            if mon_out.exists() and not args.force:
                print(f"{name} {b0}-{b1}: climatology exists")
                continue
            files, missing = baseline_files(folder, pattern, b0, b1)
            if missing:
                print(f"{name} {b0}-{b1}: waiting for {len(missing)} baseline years (first missing {missing[0]})")
                continue
            da = open_rain_years(files, var, cfg["domain"])
            m = clim.monthly(da, "sum")
            clim.stats_by(m, "month", b0, b1).to_netcdf(mon_out)
            p = clim.pentads(da, "sum")
            clim.stats_by(p, "pentad", b0, b1).to_netcdf(outdir / f"{name}_pentad_stats{tag}.nc")
            print(f"{name} {b0}-{b1}: monthly and pentad climatology written")

    for group in ("sl", "pl"):
        name = f"era5_{group}"
        if args.only and name not in args.only:
            continue
        out = outdir / f"{name}_dailyclim.nc"
        if out.exists() and not args.force:
            print(f"{name}: climatology exists")
            continue
        sub = "moisture" if group == "sl" else "circulation"
        files, missing = baseline_files(config.path(cfg, "processed", sub), f"era5_{group}_daily_*.nc", c0, c1)
        if missing:
            print(f"{name}: waiting for {len(missing)} baseline years (first missing {missing[0]})")
            continue
        ds = open_years(files)
        clim.daily_clim(ds, c0, c1).to_netcdf(out)
        print(f"{name}: daily climatology written")


if __name__ == "__main__":
    main()
