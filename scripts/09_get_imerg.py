"""Download GPM IMERG V07 Late daily rainfall for the study domain only.

Source: NASA GES DISC, product GPM_3IMERGDL (IMERG Late, daily, 0.1 deg, V07).
The Late run is used for every year, baseline and 2026 alike, so anomalies come from
one algorithm. (Final adds a monthly gauge correction but arrives about 3.5 months late.)
Daily files cover the UTC day.

Only the domain is requested from the OPeNDAP server, so each day is a few hundred kB
rather than a global file. Login uses your NASA Earthdata account from ~/.netrc:
  machine urs.earthdata.nasa.gov login <user> password <password>     (chmod 600 ~/.netrc)

  python3 scripts/09_get_imerg.py --test 2026-10-15     # one day, prints what it got
  python3 scripts/09_get_imerg.py --years 2026          # one season
  python3 scripts/09_get_imerg.py                       # 2001 to 2026, season months

Output: $EA_DATA/raw/imerg/imerg_late_v07_<year>_ea.nc  (variable 'precip', mm/day, 0.1 deg)
"""

from __future__ import annotations

import argparse
import datetime as dt
import http.cookiejar
import netrc
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import xarray as xr

from ea_ond2026 import config

URS = "urs.earthdata.nasa.gov"
OPENDAP = "https://gpm1.gesdisc.eosdis.nasa.gov/opendap/GPM_L3/GPM_3IMERGDL.07"
ARCHIVE = "https://gpm1.gesdisc.eosdis.nasa.gov/data/GPM_L3/GPM_3IMERGDL.07"
RES = 0.1


def opener():
    auth = netrc.netrc().authenticators(URS)
    if not auth:
        raise SystemExit(f"No entry for {URS} in ~/.netrc")
    pm = urllib.request.HTTPPasswordMgrWithDefaultRealm()
    pm.add_password(None, f"https://{URS}", auth[0], auth[2])
    return urllib.request.build_opener(
        urllib.request.HTTPBasicAuthHandler(pm),
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()),
    )


def indices(d: dict) -> tuple[int, int, int, int]:
    """Grid indices of the domain on the IMERG 0.1 deg grid (centres -179.95 ... 179.95)."""
    i0 = int(round((d["west"] + 180) / RES))
    i1 = int(round((d["east"] + 180) / RES)) - 1
    j0 = int(round((d["south"] + 90) / RES))
    j1 = int(round((d["north"] + 90) / RES)) - 1
    return i0, i1, j0, j1


_name_cache: dict[str, list[str]] = {}


def month_listing(op, year: int, month: int, tries: int = 6) -> list[str]:
    """File names in one month folder of the archive. Retries; a failure is reported and
    not remembered, so a later call tries again."""
    key = f"{year:04d}/{month:02d}"
    if key in _name_cache:
        return _name_cache[key]
    last = None
    for i in range(tries):
        try:
            html = op.open(f"{ARCHIVE}/{key}/", timeout=120).read().decode("utf-8", "replace")
            names = sorted(set(re.findall(r'(3B-DAY-L\.MS\.MRG\.3IMERG\.\d{8}[^"<>]*?\.nc4)', html)))
            if names:
                _name_cache[key] = names
                return names
            last = "listing has no IMERG files"
        except Exception as exc:  # noqa: BLE001
            last = exc
        time.sleep(10 * (i + 1))
    print(f"  listing {key} failed: {last}", flush=True)
    return []


def file_name(op, day: dt.date) -> str | None:
    """The daily file name, found from the archive listing (the version letter varies)."""
    hits = [n for n in month_listing(op, day.year, day.month) if f".{day:%Y%m%d}-" in n]
    return hits[-1] if hits else None


def subset_urls(name: str, day: dt.date, d: dict) -> list[str]:
    i0, i1, j0, j1 = indices(d)
    base = f"{OPENDAP}/{day:%Y/%m}/{name}"
    dap4 = (f"{base}.dap.nc4?dap4.ce=/precipitation[0][{i0}:{i1}][{j0}:{j1}];"
            f"/lon[{i0}:{i1}];/lat[{j0}:{j1}];/time")
    dap2 = f"{base}.nc4?precipitation[0:0][{i0}:{i1}][{j0}:{j1}],lon[{i0}:{i1}],lat[{j0}:{j1}],time"
    return [dap4, dap2]


def fetch_day(op, day: dt.date, d: dict, tmpdir, tries: int = 5) -> xr.DataArray | None:
    name = file_name(op, day)
    if name is None:
        return None
    dest = tmpdir / f"imerg_{day:%Y%m%d}_{d['south']:g}_{d['north']:g}_{d['west']:g}_{d['east']:g}.nc4"
    if not (dest.exists() and dest.stat().st_size > 0):
        last_exc = None
        for url in subset_urls(name, day, d):
            for i in range(tries):
                try:
                    data = op.open(url, timeout=180).read()
                    if data[:4] in (b"\x89HDF", b"CDF\x01", b"CDF\x02"):
                        dest.write_bytes(data)
                        break
                    raise ValueError(f"not a netCDF response ({data[:60]!r})")
                except urllib.error.HTTPError as exc:
                    last_exc = exc
                    if exc.code in (400, 403, 404):
                        break                                  # try the other URL form
                    time.sleep(10 * (i + 1))
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    time.sleep(10 * (i + 1))
            if dest.exists():
                break
        if not dest.exists():
            raise RuntimeError(f"{day}: subset failed ({last_exc})")
    with xr.open_dataset(dest) as ds:
        p = ds["precipitation"].load()
    p = p.squeeze(drop=True)
    if p.dims[0] in ("lon", "longitude"):
        p = p.transpose()
    p = p.rename({"lat": "latitude", "lon": "longitude"}).sortby("latitude")
    p = p.where(p >= 0)
    return p.expand_dims(time=[pd.Timestamp(day)])


def season_days(year: int, months: list[int]) -> list[dt.date]:
    end = min(dt.date(year, 12, 31), dt.date.today() - dt.timedelta(days=1))
    days = pd.date_range(f"{year}-01-01", end, freq="D")
    return [x.date() for x in days if x.month in months]


def main() -> None:
    cfg = config.load()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--years", nargs="+", type=int, default=list(range(2001, 2027)))
    ap.add_argument("--test", help="fetch one day (YYYY-MM-DD) and describe it")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    d = cfg["domain"]
    op = opener()
    out = config.path(cfg, "raw", "imerg")
    out.mkdir(parents=True, exist_ok=True)

    if args.test:
        day = dt.date.fromisoformat(args.test)
        tmp = config.path(cfg, "work", "tmp", "imerg_test")
        tmp.mkdir(parents=True, exist_ok=True)
        print("file name :", file_name(op, day))
        p = fetch_day(op, day, d, tmp)
        print(p)
        print(f"domain mean {float(p.mean()):.2f} mm/day, max {float(p.max()):.1f} mm/day, "
              f"lat {float(p.latitude[0])} to {float(p.latitude[-1])}, lon {float(p.longitude[0])} to {float(p.longitude[-1])}")
        return

    months = cfg["era5"]["months"]
    for year in args.years:
        target = out / f"imerg_late_v07_{year}_ea.nc"
        days = season_days(year, months)
        if not days:
            continue
        if target.exists():
            with xr.open_dataset(target) as old:
                have = pd.Timestamp(old["time"].values[-1]).date()
                whole = config.covers(old, d)
            if not whole:
                print(f"{year}: {target.name} does not cover the domain, redoing")
            elif have >= days[-1]:
                print(f"{year}: already have {target.name} to {have}")
                continue
        tmp = config.path(cfg, "work", "tmp", f"imerg_{year}")
        tmp.mkdir(parents=True, exist_ok=True)
        for m in sorted({x.month for x in days}):      # listings one at a time, before the workers start
            month_listing(op, year, m)
        try:
            with ThreadPoolExecutor(args.workers) as pool:
                parts = list(pool.map(lambda day: fetch_day(op, day, d, tmp), days))
        except Exception as exc:  # noqa: BLE001
            print(f"{year}: FAILED ({exc}). Days already fetched are kept; rerun to continue.", flush=True)
            continue
        missing = [day for day, p in zip(days, parts) if p is None]
        parts = [p for p in parts if p is not None]
        if not parts:
            print(f"{year}: no files found")
            continue
        if missing:
            print(f"{year}: {len(missing)} days not found on the server, first {missing[0]}; "
                  f"saving the {len(parts)} found. Rerun later to fill them.", flush=True)
        da = xr.concat(parts, dim="time").rename("precip").astype("float32")
        da.attrs = {"units": "mm/day", "source": "GPM IMERG V07 Late daily (GPM_3IMERGDL), UTC day"}
        da.to_dataset().to_netcdf(target, encoding={"precip": {"zlib": True, "complevel": 4}})
        for f in tmp.glob("*.nc4"):
            f.unlink()
        tmp.rmdir()
        t = pd.DatetimeIndex(da["time"].values)
        print(f"{year}: saved {target.name} ({len(t)} days, {t[0].date()} to {t[-1].date()})", flush=True)


if __name__ == "__main__":
    main()
