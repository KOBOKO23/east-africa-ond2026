"""Download CHIRPS daily rainfall and cut it to the study domain.

Source: Climate Hazards Center, UC Santa Barbara (data.chc.ucsb.edu).
One global netCDF per year is downloaded to $EA_WORK/tmp, cut to the domain and
season months, saved to $EA_DATA/raw/chirps/, and the global file is deleted.

Run a connection test first (one year only):
    source env.sh && python3 scripts/03_get_chirps.py --years 2026
Then the full record:
    python3 scripts/03_get_chirps.py

If Atos cannot reach data.chc.ucsb.edu, run this on the Mac with EA_DATA set,
then copy the cut files to Atos with scp.
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request

import xarray as xr

from ea_ond2026 import config

BASE = "https://data.chc.ucsb.edu/products/CHIRPS-{v}/global_daily/netcdf/{res}"
NAME = "chirps-v{v}.{year}.days_{res}.nc"


def fetch(url: str, dest) -> None:
    print(f"  downloading {url}")
    with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)


def main() -> None:
    cfg = config.load()
    c = cfg["chirps"]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--years", nargs="+", type=int,
                    default=list(range(c["first_year"], c["last_year"] + 1)))
    ap.add_argument("--resolution", default=c["resolution"], choices=["p25", "p05"])
    ap.add_argument("--all-months", action="store_true", help="keep every month, not only the season")
    args = ap.parse_args()

    d = cfg["domain"]
    months = cfg["era5"]["months"]
    tmp = config.path(cfg, "work", "tmp")
    out = config.path(cfg, "raw", "chirps")
    tmp.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    for year in args.years:
        target = out / f"chirps_{args.resolution}_{year}_ea.nc"
        if target.exists():
            print(f"{year}: already have {target.name}")
            continue
        name = NAME.format(v=c["version"], year=year, res=args.resolution)
        url = f"{BASE.format(v=c['version'], res=args.resolution)}/{name}"
        g = tmp / name
        try:
            fetch(url, g)
        except Exception as exc:  # noqa: BLE001
            print(f"{year}: download failed ({exc}). For the current year try the preliminary product.")
            continue
        ds = xr.open_dataset(g)
        ds = ds.sel(latitude=slice(d["south"], d["north"]), longitude=slice(d["west"], d["east"]))
        if not args.all_months:
            ds = ds.sel(time=ds["time"].dt.month.isin(months))
        ds.to_netcdf(target, encoding={"precip": {"zlib": True, "complevel": 4}})
        ds.close()
        g.unlink()
        print(f"{year}: saved {target.name}")


if __name__ == "__main__":
    main()
