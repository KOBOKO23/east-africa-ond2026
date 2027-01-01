"""Download the MERRA-2 monthly fields for the robustness check of the circulation results.

What is fetched, for October, November and December of 1980 to 2026 (only the boxes needed):
  asm  U, V, OMEGA on the 25 levels from 1000 to 100 hPa, 12S to 12N, all longitudes
       (equatorial sections, the anomalous ascent and its boundary, 500 hPa omega over
       East Africa, 200 hPa divergence, 850 hPa zonal wind)
  int  UFLXQV, VFLXQV, vertically integrated moisture flux, over the study domain
  slv  TQV, column water vapour, over the study domain
Files: $EA_DATA/raw/merra2/<kind>/merra2_<kind>_<YYYYMM>.nc4. Files on disk are kept, so
the script can be rerun to fill gaps, and later for December 2026 once it is published.

Needs ~/.netrc with a NASA Earthdata login and the "NASA GESDISC DATA ARCHIVE" application
approved in the Earthdata profile (see src/ea_ond2026/merra2.py). Run on a login node or
in an ecinteractive session, which can reach the internet:

  source env.sh
  python3 scripts/20_merra2_get.py --probe        # one small request, to check the login
  python3 scripts/20_merra2_get.py                # everything (about 1.3 GB)
  python3 scripts/20_merra2_get.py --years 2026   # only 2026
"""

from __future__ import annotations

import argparse
import time

from ea_ond2026 import config, merra2

MONTHS = (10, 11, 12)
FIRST, LAST = 1980, 2026


def requests_for(cfg):
    d = cfg["domain"]
    lat3 = (merra2.lat_index(-12.0), merra2.lat_index(12.0))
    lev = (0, merra2.level_index(100))
    lon = (0, 575)
    lat2 = (merra2.lat_index(d["south"] - 1.0), merra2.lat_index(d["north"] + 1.0))
    lon2 = (merra2.lon_index(d["west"] - 1.0), merra2.lon_index(d["east"] + 1.0))
    t = (0, 0)
    return {
        "asm": {v: (t, lev, lat3, lon) for v in ("U", "V", "OMEGA")},
        "int": {v: (t, lat2, lon2) for v in ("UFLXQV", "VFLXQV")},
        "slv": {"TQV": (t, lat2, lon2)},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--years", nargs="+", type=int)
    ap.add_argument("--kinds", nargs="+", default=["asm", "int", "slv"])
    ap.add_argument("--probe", action="store_true", help="fetch November 2020 TQV only")
    args = ap.parse_args()
    cfg = config.load()
    reqs = requests_for(cfg)
    raw = config.path(cfg, "raw", "merra2")
    sess = merra2.session()
    for kind in args.kinds:                 # fail at once if the collections cannot be found
        print(f"{kind}: collection {merra2.concept_id(kind)}", flush=True)

    if args.probe:
        target = raw / "probe" / "merra2_slv_202011.nc4"
        target.unlink(missing_ok=True)
        print(merra2.url("slv", 2020, 11, reqs["slv"]))
        print(merra2.fetch(sess, "slv", 2020, 11, reqs["slv"], target))
        return

    years = args.years or list(range(FIRST, LAST + 1))
    missing = []
    for y in years:
        for m in MONTHS:
            for kind in args.kinds:
                target = raw / kind / f"merra2_{kind}_{y}{m:02d}.nc4"
                for attempt in range(3):
                    try:
                        status = merra2.fetch(sess, kind, y, m, reqs[kind], target)
                        break
                    except Exception as exc:          # network hiccup: try again
                        status = f"error {exc.__class__.__name__}: {str(exc)[:160]}"
                        time.sleep(10 * (attempt + 1))
                if status not in ("ok", "exists"):
                    missing.append(f"{kind} {y}-{m:02d}: {status}")
                print(f"{kind} {y}-{m:02d}: {status}", flush=True)
    print(f"\n{len(missing)} not fetched")
    for line in missing:
        print("  " + line)


if __name__ == "__main__":
    main()
