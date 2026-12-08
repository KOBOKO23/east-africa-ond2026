"""Download CHIRPS v3 daily rainfall for the season months, cut to the study domain.

Source: Climate Hazards Center, UC Santa Barbara, https://data.chc.ucsb.edu/products/CHIRPS/v3.0/
Layout (checked 8 Dec 2026):
  daily/final/rnl/p25/<year>/chirps-v3.0.rnl.<yyyy>.<mm>.<dd>.tif   0.25 deg, one GeoTIFF per day
  daily/final/sat/p25/<year>/...                                    same, IMERG based split, from 1998
  daily/prelim/sat/<year>/...                                       preliminary, recent weeks
The yearly 0.05 deg netCDF files are about 4.5 GB each, so they are not used.

For each year the season days (Aug to Dec) are fetched in parallel, cut to the domain,
stacked into one netCDF in $EA_DATA/raw/chirps/, and the GeoTIFFs deleted.
Preliminary 0.05 deg days are averaged to the 0.25 deg grid so they line up with final.

  python3 scripts/03_get_chirps.py --list --years 2026 1991    # count files, fetch nothing
  python3 scripts/03_get_chirps.py --years 2026                # one year
  python3 scripts/03_get_chirps.py                             # 1991 to 2026 (about 3 min a year)
  python3 scripts/03_get_chirps.py --prelim --years 2026       # recent weeks from prelim

The rnl daily split uses ERA5. When daily CHIRPS timing is compared with ERA5,
check against the sat variant too, since the two are not independent within a pentad.
"""

from __future__ import annotations

import argparse
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ea_ond2026 import config, geotiff

ROOT = "https://data.chc.ucsb.edu/products/CHIRPS/v{v}/daily"
PAUSE = 0.5          # seconds between downloads in each worker, to stay under the rate limit
DAY_RE = re.compile(r"(\d{4})\.(\d{2})\.(\d{2})\.tif$")


def listing(url: str, tries: int = 3) -> list[str]:
    for i in range(tries):
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/", timeout=90) as r:
                html = r.read().decode("utf-8", "replace")
            names = re.findall(r'href="([^"?#]+)"', html)
            return [n for n in names if not n.startswith(("/", "..", "http"))]
        except Exception:  # noqa: BLE001
            time.sleep(5 * (i + 1))
    return []


def day_files(base: str, year: int, months: list[int] | None, prelim: bool) -> list[tuple[pd.Timestamp, str]]:
    folders = [f"{base}/{year}"] if prelim else [f"{base}/p25/{year}"]
    out = []
    for url in folders:
        for n in listing(url):
            m = DAY_RE.search(n)
            if not m:
                continue
            day = pd.Timestamp(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            if months is None or day.month in months:
                out.append((day, f"{url}/{n}"))
        if out:
            break
    return sorted(out)


def fetch(url: str, dest: Path, tries: int = 8) -> Path:
    """Download one file. CHC rate limits (HTTP 429), so wait and retry, honouring
    the server's Retry-After when it sends one."""
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                dest.write_bytes(r.read())
            time.sleep(PAUSE)
            return dest
        except urllib.error.HTTPError as exc:
            if exc.code == 404 or i == tries - 1:
                raise
            wait = 30 * (i + 1)
            if exc.code == 429:
                try:
                    wait = max(wait, int(exc.headers.get("Retry-After", wait)))
                except ValueError:
                    pass
            time.sleep(wait)
        except Exception:  # noqa: BLE001
            if i == tries - 1:
                raise
            time.sleep(10 * (i + 1))
    return dest


def cut(da: xr.DataArray, d: dict) -> xr.DataArray:
    lats = da["latitude"].values
    ys = slice(d["south"], d["north"]) if lats[0] < lats[-1] else slice(d["north"], d["south"])
    da = da.sel(latitude=ys, longitude=slice(d["west"], d["east"]))
    res = abs(float(da["longitude"][1] - da["longitude"][0]))
    if res < 0.2:                                   # 0.05 deg prelim: average to 0.25 deg
        k = int(round(0.25 / res))
        da = da.coarsen(latitude=k, longitude=k, boundary="trim").mean()
        da = da.assign_coords(latitude=np.round(da["latitude"], 4), longitude=np.round(da["longitude"], 4))
    return da.sortby("latitude")


def main() -> None:
    cfg = config.load()
    c = cfg["chirps"]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--years", nargs="+", type=int,
                    default=list(range(c["first_year"], c["last_year"] + 1)))
    ap.add_argument("--variant", default=c["variant"], choices=["rnl", "sat"])
    ap.add_argument("--prelim", action="store_true", help="preliminary product (sat only)")
    ap.add_argument("--all-months", action="store_true", help="every month, not only the season")
    ap.add_argument("--list", action="store_true", help="only count the files that would be fetched")
    ap.add_argument("--workers", type=int, default=2, help="parallel downloads; CHC rate limits above a few")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    stage = "prelim" if args.prelim else "final"
    variant = "sat" if args.prelim else args.variant
    base = f"{ROOT.format(v=c['version'])}/{stage}/{variant}"
    d = cfg["domain"]
    months = None if args.all_months else cfg["era5"]["months"]
    out = config.path(cfg, "raw", "chirps")
    out.mkdir(parents=True, exist_ok=True)

    for year in args.years:
        target = out / f"chirps3_{stage}_{variant}_{year}_ea.nc"
        files = day_files(base, year, months, args.prelim)
        if not files:
            print(f"{year}: no daily files found under {base}")
            continue
        first, last = files[0][0].date(), files[-1][0].date()
        if args.list:
            print(f"{year}: {len(files)} days, {first} to {last}  e.g. {files[0][1]}")
            continue
        if target.exists() and not args.force:
            with xr.open_dataset(target) as old:
                have = pd.Timestamp(old["time"].values[-1]).date()
                whole = config.covers(old, d)
            if not whole:
                print(f"{year}: {target.name} does not cover the domain, redoing")
            elif have >= last:
                print(f"{year}: already have {target.name} to {have}")
                continue
        try:
            process_year(cfg, year, files, target, stage, variant, d, args.workers)
        except Exception as exc:  # noqa: BLE001
            print(f"{year}: FAILED ({exc}). Days already fetched are kept; rerun to continue.", flush=True)


def process_year(cfg, year, files, target, stage, variant, d, workers) -> None:
    c = cfg["chirps"]
    first, last = files[0][0].date(), files[-1][0].date()
    tmp = config.path(cfg, "work", "tmp", f"chirps_{stage}_{year}")
    tmp.mkdir(parents=True, exist_ok=True)
    jobs = [(url, tmp / url.rsplit("/", 1)[1]) for _, url in files]
    with ThreadPoolExecutor(workers) as pool:
        paths = list(pool.map(lambda j: j[1] if j[1].exists() and j[1].stat().st_size > 0 else fetch(*j), jobs))
    days = [cut(geotiff.read(p), d) for p in paths]
    da = xr.concat(days, dim=pd.Index([t for t, _ in files], name="time")).rename("precip")
    da.attrs = {"units": "mm/day", "source": f"CHIRPS v{c['version']} daily {stage} {variant}"}
    da.to_dataset().to_netcdf(target, encoding={"precip": {"zlib": True, "complevel": 4, "dtype": "float32"}})
    for p in paths:
        p.unlink()
    tmp.rmdir()
    print(f"{year}: saved {target.name} ({len(files)} days, {first} to {last})", flush=True)


if __name__ == "__main__":
    main()
