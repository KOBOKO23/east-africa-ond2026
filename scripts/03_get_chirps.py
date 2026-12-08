"""Download CHIRPS v3 daily rainfall and cut it to the study domain and season months.

Source: Climate Hazards Center, UC Santa Barbara, https://data.chc.ucsb.edu/products/CHIRPS/v3.0/
Layout (checked 8 Dec 2026):
  daily/final/rnl/   pentads split into days with ERA5, 1990 onward
  daily/final/sat/   pentads split into days with IMERG, 1998 onward
  daily/prelim/sat/  preliminary, recent weeks not yet in final
Each variant has a p25/ folder (0.25 deg) and netcdf/byYear/ (0.05 deg).

The script lists the folders to find the file for each year, so file names are not
hard coded. Final data for a month appears in the third week of the following month.

  python3 scripts/03_get_chirps.py --list --years 2026      # show what it would fetch
  python3 scripts/03_get_chirps.py --years 2026             # test one year
  python3 scripts/03_get_chirps.py                          # 1991 to 2026
  python3 scripts/03_get_chirps.py --prelim --years 2026    # recent weeks from prelim

Note: the rnl daily split uses ERA5. When daily CHIRPS timing is compared with ERA5,
check against the sat variant too, since the two are not independent within a pentad.
"""

from __future__ import annotations

import argparse
import re
import shutil
import urllib.request

import xarray as xr

from ea_ond2026 import config

ROOT = "https://data.chc.ucsb.edu/products/CHIRPS/v{v}/daily"


def listing(url: str) -> list[str]:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/", timeout=60) as r:
            html = r.read().decode("utf-8", "replace")
    except Exception:  # noqa: BLE001
        return []
    names = re.findall(r'href="([^"?#]+)"', html)
    return [n for n in names if not n.startswith(("/", "..", "http"))]


def find_file(base: str, year: int, prefer_p25: bool) -> str | None:
    """Search the variant folder for a netCDF holding the whole year."""
    folders = (["p25", "p25/byYear", "netcdf/byYear"] if prefer_p25
               else ["netcdf/byYear", "p25", "p25/byYear"])
    for sub in folders:
        url = f"{base}/{sub}"
        names = listing(url)
        hits = [n for n in names if n.endswith(".nc") and str(year) in n]
        if hits:
            # a whole-year file has the year but no month after it
            whole = [h for h in hits if not re.search(rf"{year}[._-]?\d\d[._-]", h)] or hits
            return f"{url}/{sorted(whole)[0]}"
        # one more level, e.g. p25/<year>/ or p25/netcdf/
        for d in [n for n in names if n.endswith("/")]:
            if str(year) in d or "netcdf" in d or "byYear" in d:
                inner = listing(f"{url}/{d}")
                hits = [n for n in inner if n.endswith(".nc") and str(year) in n]
                if hits:
                    return f"{url}/{d.rstrip('/')}/{sorted(hits)[0]}"
    return None


def fetch(url: str, dest) -> None:
    print(f"  downloading {url}")
    with urllib.request.urlopen(url, timeout=300) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)


def cut(ds: xr.Dataset, d: dict, months: list[int] | None) -> xr.Dataset:
    lat = "latitude" if "latitude" in ds.coords else "lat"
    lon = "longitude" if "longitude" in ds.coords else "lon"
    lats = ds[lat].values
    ys = slice(d["south"], d["north"]) if lats[0] < lats[-1] else slice(d["north"], d["south"])
    ds = ds.sel({lat: ys, lon: slice(d["west"], d["east"])})
    if months:
        ds = ds.sel(time=ds["time"].dt.month.isin(months))
    return ds


def main() -> None:
    cfg = config.load()
    c = cfg["chirps"]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--years", nargs="+", type=int,
                    default=list(range(c["first_year"], c["last_year"] + 1)))
    ap.add_argument("--variant", default=c["variant"], choices=["rnl", "sat"])
    ap.add_argument("--prelim", action="store_true", help="use the preliminary product (sat only)")
    ap.add_argument("--all-months", action="store_true", help="keep every month, not only the season")
    ap.add_argument("--list", action="store_true", help="only show which files would be fetched")
    args = ap.parse_args()

    stage = "prelim" if args.prelim else "final"
    variant = "sat" if args.prelim else args.variant
    base = f"{ROOT.format(v=c['version'])}/{stage}/{variant}"
    prefer_p25 = c["resolution"] == "p25"

    d = cfg["domain"]
    months = None if args.all_months else cfg["era5"]["months"]
    tmp = config.path(cfg, "work", "tmp")
    out = config.path(cfg, "raw", "chirps")
    tmp.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    for year in args.years:
        target = out / f"chirps3_{stage}_{variant}_{year}_ea.nc"
        url = find_file(base, year, prefer_p25)
        if url is None:
            print(f"{year}: no file found under {base}")
            continue
        if args.list:
            print(f"{year}: {url}")
            continue
        if target.exists() and not args.prelim:
            print(f"{year}: already have {target.name}")
            continue
        g = tmp / url.rsplit("/", 1)[1]
        try:
            fetch(url, g)
        except Exception as exc:  # noqa: BLE001
            print(f"{year}: download failed ({exc})")
            continue
        with xr.open_dataset(g) as ds:
            sub = cut(ds, d, months).load()
        enc = {v: {"zlib": True, "complevel": 4} for v in sub.data_vars}
        sub.to_netcdf(target, encoding=enc)
        g.unlink()
        t = sub["time"].values
        print(f"{year}: saved {target.name}  ({str(t[0])[:10]} to {str(t[-1])[:10]}, vars {list(sub.data_vars)})")


if __name__ == "__main__":
    main()
