"""Download TAMSAT v3.1 daily rainfall (0.25 deg regridded) and cut it to the domain.

Source: TAMSAT, University of Reading. TAMSAT v3.1 (released 1 July 2020), 1983 to present.
The provider's 0.25 deg regridded daily file holds the whole record in one netCDF
(about 1 to 1.2 GB). It is found by reading the 'Regridded files' page, downloaded once
to $EA_WORK/tmp, cut to the domain and season months, and written one file per year:
  $EA_DATA/raw/tamsat/tamsat31_p25_<year>_ea.nc   (variable 'rfe_filled' kept as 'precip')

'rfe_filled' is used: it has estimates for every day, including days recovered where
satellite imagery was missing; 'rfe' is left empty on those days.

  python3 scripts/08_get_tamsat.py --find      # show the file it would download
  python3 scripts/08_get_tamsat.py             # download and split, 1991 to 2026
  python3 scripts/08_get_tamsat.py --url URL   # use a given file instead of searching

Citation: Maidment et al. (2017) Sci. Data 4:170063; Tarnavsky et al. (2014) JAMC;
Maidment et al. (2014) JGR.
"""

from __future__ import annotations

import argparse
import re
import shutil
import time
import urllib.request

import pandas as pd
import xarray as xr

from ea_ond2026 import config

PAGES = [
    "https://ourresearch.reading.ac.uk/tamsat/regridded-files/",
    "https://research.reading.ac.uk/tamsat/regridded-files/",
]


def get(url: str, timeout: int = 90) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research download)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def find_daily_p25() -> str | None:
    """The 0.25 deg daily link on the regridded files page."""
    for page in PAGES:
        try:
            html = get(page).decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            continue
        links = re.findall(r'href="([^"]+\.nc[^"]*)"', html)
        daily = [u for u in links if "daily" in u.lower() and ("0.25" in u or "025" in u or "p25" in u.lower())]
        if daily:
            return daily[0]
        if links:
            print("Links found on the page, none clearly daily 0.25 deg:")
            for u in links:
                print("  ", u)
    return None


def download(url: str, dest, tries: int = 4) -> None:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research download)"})
            with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 22)
            return
        except Exception:  # noqa: BLE001
            if i == tries - 1:
                raise
            time.sleep(30 * (i + 1))


def main() -> None:
    cfg = config.load()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--find", action="store_true", help="only print the file URL")
    ap.add_argument("--url", help="download this file instead of searching the page")
    ap.add_argument("--first-year", type=int, default=cfg["chirps"]["first_year"])
    ap.add_argument("--keep", action="store_true", help="keep the full downloaded file")
    args = ap.parse_args()

    url = args.url or find_daily_p25()
    if not url:
        print("Could not find the 0.25 deg daily file. Open the TAMSAT 'Regridded files' page, "
              "copy the daily 0.25 deg link and rerun with --url.")
        return
    print(f"file: {url}")
    if args.find:
        return

    tmp = config.path(cfg, "work", "tmp")
    out = config.path(cfg, "raw", "tamsat")
    tmp.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    full = tmp / url.rsplit("/", 1)[1].split("?")[0]
    if not full.exists():
        print("downloading (about 1 GB) ...", flush=True)
        download(url, full)

    ds = xr.open_dataset(full)
    print("variables:", list(ds.data_vars))
    print("time attributes:", dict(ds["time"].attrs))
    for k, v in ds.attrs.items():
        if any(w in k.lower() for w in ("time", "period", "accum", "version", "title", "history")):
            print(f"  {k}: {str(v)[:200]}")
    var = "rfe_filled" if "rfe_filled" in ds else ("rfe" if "rfe" in ds else list(ds.data_vars)[0])
    lat = "lat" if "lat" in ds.coords else "latitude"
    lon = "lon" if "lon" in ds.coords else "longitude"
    d = cfg["domain"]
    lats = ds[lat].values
    ys = slice(d["south"], d["north"]) if lats[0] < lats[-1] else slice(d["north"], d["south"])
    da = ds[var].sel({lat: ys, lon: slice(d["west"], d["east"])})
    da = da.rename({lat: "latitude", lon: "longitude"}).sortby("latitude").rename("precip")
    months = cfg["era5"]["months"]
    da = da.sel(time=da["time"].dt.month.isin(months))
    da.attrs.update({"units": "mm/day", "source": f"TAMSAT v3.1 daily, 0.25 deg regridded, variable {var}"})

    years = sorted(set(pd.DatetimeIndex(da["time"].values).year))
    for y in [y for y in years if y >= args.first_year]:
        sub = da.sel(time=str(y)).load()
        target = out / f"tamsat31_p25_{y}_ea.nc"
        sub.to_dataset().to_netcdf(target, encoding={"precip": {"zlib": True, "complevel": 4, "dtype": "float32"}})
        t = pd.DatetimeIndex(sub["time"].values)
        print(f"{y}: {target.name} ({len(t)} days, {t[0].date()} to {t[-1].date()})", flush=True)
    ds.close()
    if not args.keep:
        full.unlink()


if __name__ == "__main__":
    main()
