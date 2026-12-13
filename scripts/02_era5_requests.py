"""Write one MARS request file per year and field group for ERA5 over the domain.

Groups:
  pl   : u, v, q, w, z at 850, 700, 500, 200 hPa, 00/06/12/18 UTC
  sl   : TCWV, vertically integrated moisture flux (east, north) and its divergence, MSLP, SST
  tp   : total precipitation (forecast field, hourly steps from 06 and 18 UTC)
  sstm : monthly mean SST over the tropical oceans (30S to 30N, all longitudes, 1 deg),
         every month, for Nino3.4 and the two IOD poles (stream moda)
  walker : monthly means (stream moda) of u, v, w (omega) and divergence on 12 pressure
           levels 1000 to 100 hPa, 40S to 40N, all longitudes, 1 deg, every month: the
           Walker circulation (equatorial height-longitude sections, 200 hPa velocity
           potential and divergent wind) over the whole Indo-Pacific
  mjo_u  : u at 850 and 200 hPa, 15S to 15N, all longitudes, 2.5 deg, 00/06/12/18 UTC,
           every month, for the MJO index (12_mjo_rmm.py)
  mjo_olr: top net thermal radiation (forecast, steps 1 to 12 by 1 from 06 and 18 UTC), same
           belt and grid, every month; OLR = -ttr / seconds

pl, sl and tp: season months (Aug to Dec) only, for 1991 to 2026. tp also goes back to
1980 (era5.tp_first_year) so index regressions use 1980 to 2026.

Each run writes its own task list (--tasks-file), so a running job is never disturbed:
  python3 scripts/02_era5_requests.py --groups tp --first-year 1980 --last-year 1990 --tasks-file tasks_tp1980.txt
  python3 scripts/02_era5_requests.py --groups sstm --tasks-file tasks_sstm.txt
  python3 scripts/02_era5_requests.py --groups mjo_u mjo_olr --first-year 1979 --tasks-file tasks_mjo.txt
  python3 scripts/02_era5_requests.py --groups walker --first-year 1980 --tasks-file tasks_walker.txt
  sbatch --export=ALL,TASKS=tasks_sstm.txt jobs/era5_get.sbatch
Requests go to $EA_WORK/mars/requests; GRIB lands in $EA_DATA/raw/era5/<group>/.

Run:   source env.sh && python3 scripts/02_era5_requests.py
Then:  sbatch jobs/era5_get.sbatch   (8 array tasks share the requests)

Dates later than about 6 days before today are left out; rerun this script after
the season ends to fetch the rest. Files already on disk are skipped.

Forecast steps are written with an explicit increment (step=1/to/12/by/1): without
"by/1" MARS returns only the first step of each forecast (found 9 Dec 2026).

ERA5 in MARS: final data is expver=1. The most recent two to three months are only in
the preliminary ERA5T stream, expver=5. For 2026 this script asks for Aug and Sep with
expver=1 and Oct to Dec with expver=5. If a 2026 request returns no fields, check which
months are final with 'mars list' and adjust FINAL_UNTIL below.
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt

from ea_ond2026 import config

FINAL_UNTIL = (2026, 9)   # last final ERA5 month, expver=1 (checked with mars on 8 Dec 2026)

PARAM_CODES = {
    "u": "131.128", "v": "132.128", "q": "133.128", "w": "135.128", "z": "129.128",
    "tcwv": "137.128", "msl": "151.128", "sst": "34.128", "tp": "228.128",
    "ttr": "179.128",
    "d": "155.128",
    "p71.162": "71.162", "p72.162": "72.162", "p84.162": "84.162",
}


LATENCY_DAYS = 6          # ERA5T appears about 5 days behind real time


def date_range(year: int, m0: int, m1: int) -> str | None:
    """MARS date range, cut so it never asks for days ERA5 does not have yet."""
    first = dt.date(year, m0, 1)
    last = dt.date(year, m1, calendar.monthrange(year, m1)[1])
    latest = dt.date.today() - dt.timedelta(days=LATENCY_DAYS)
    last = min(last, latest)
    if last < first:
        return None
    return f"{first:%Y-%m-%d}/to/{last:%Y-%m-%d}"


def monthly_dates(year: int, m0: int, m1: int) -> str | None:
    """First-of-month dates for monthly means, only months that are complete and published."""
    latest = dt.date.today() - dt.timedelta(days=LATENCY_DAYS)
    ds = [dt.date(year, m, 1) for m in range(m0, m1 + 1)
          if dt.date(year, m, calendar.monthrange(year, m)[1]) < latest]
    return "/".join(f"{d:%Y-%m-%d}" for d in ds) if ds else None


def chunks(year: int, months: list[int]):
    """(expver, first month, last month) pieces for one year."""
    m0, m1 = min(months), max(months)
    fy, fm = FINAL_UNTIL
    if year < fy or (year == fy and m1 <= fm):
        return [("1", m0, m1)]
    if year > fy:
        return [("5", m0, m1)]
    return [("1", m0, fm), ("5", fm + 1, m1)]


def request(group: str, expver: str, dates: str, cfg: dict, target: str) -> str:
    e = cfg["era5"]
    area = config.mars_area(cfg)
    grid = f"{cfg['grid_deg']}/{cfg['grid_deg']}"
    common = [
        "class=ea", f"expver={expver}", "stream=oper", f"date={dates}",
        f"grid={grid}", f"area={area}", f'target="{target}"',
    ]
    if group == "pl":
        params = "/".join(PARAM_CODES[p] for p in e["pl_params"])
        levels = "/".join(str(x) for x in e["pressure_levels"])
        body = ["type=an", "levtype=pl", f"levelist={levels}", f"param={params}",
                f"time={'/'.join(t + ':00' for t in e['times'])}"]
    elif group == "sl":
        params = "/".join(PARAM_CODES[p] for p in e["sl_params"] if p != "tp")
        body = ["type=an", "levtype=sfc", f"param={params}",
                f"time={'/'.join(t + ':00' for t in e['times'])}"]
    elif group == "sstm":
        common = [c for c in common if not c.startswith(("grid=", "area="))]
        common += ["grid=1.0/1.0", "area=30/-180/-30/180"]
        body = ["type=an", "levtype=sfc", f"param={PARAM_CODES['sst']}"]
        common = [c if not c.startswith("stream=") else "stream=moda" for c in common]
    elif group == "walker":
        common = [c for c in common if not c.startswith(("grid=", "area="))]
        common += ["grid=1.0/1.0", "area=40/0/-40/359"]
        common = [c if not c.startswith("stream=") else "stream=moda" for c in common]
        body = ["type=an", "levtype=pl",
                "levelist=1000/925/850/700/600/500/400/300/250/200/150/100",
                "param=" + "/".join(PARAM_CODES[p] for p in ("u", "v", "w", "d"))]
    elif group in ("mjo_u", "mjo_olr"):
        common = [c for c in common if not c.startswith(("grid=", "area="))]
        common += ["grid=2.5/2.5", "area=15/0/-15/357.5"]
        if group == "mjo_u":
            body = ["type=an", "levtype=pl", "levelist=850/200", f"param={PARAM_CODES['u']}",
                    "time=00:00/06:00/12:00/18:00"]
        else:
            body = ["type=fc", "levtype=sfc", f"param={PARAM_CODES['ttr']}",
                    "time=06:00/18:00", "step=1/to/12/by/1"]
    elif group == "tp":
        body = ["type=fc", "levtype=sfc", f"param={PARAM_CODES['tp']}",
                "time=06:00/18:00", "step=1/to/12/by/1"]
    else:
        raise ValueError(group)
    return "retrieve,\n  " + ",\n  ".join(body + common) + "\n"


def main() -> None:
    cfg = config.load()
    e = cfg["era5"]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--groups", nargs="+", default=["pl", "sl", "tp"])
    ap.add_argument("--first-year", type=int, default=e["first_year"])
    ap.add_argument("--last-year", type=int, default=e["last_year"])
    ap.add_argument("--tasks-file", default="tasks.txt",
                    help="task list name; use a new one while another job is running")
    args = ap.parse_args()

    reqdir = config.path(cfg, "work", "mars", "requests")
    reqdir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for group in args.groups:
        outdir = config.path(cfg, "raw", "era5", group)
        outdir.mkdir(parents=True, exist_ok=True)
        for year in range(args.first_year, args.last_year + 1):
            months = list(range(1, 13)) if group in ("sstm", "walker", "mjo_u", "mjo_olr") else e["months"]
            for expver, m0, m1 in chunks(year, months):
                if group in ("sstm", "walker"):
                    dates = monthly_dates(year, m0, m1)
                else:
                    dates = date_range(year, m0, m1)
                if dates is None:
                    continue
                d0, d1 = (x.replace("-", "") for x in (dates.split("/to/") if "/to/" in dates
                                                        else (dates.split("/")[0], dates.split("/")[-1])))
                # the end date is in the name, so a later rerun of a partial month makes a new file
                tag = f"era5_{group}_{d0}_{d1}_e{expver}"
                target = outdir / f"{tag}.grib"
                if target.exists() and target.stat().st_size > 0:
                    continue
                text = request(group, expver, dates, cfg, str(target))
                req = reqdir / f"{tag}.req"
                req.write_text(text)
                tasks.append(str(req))
    # the job reads this list by task number, so the order never shifts while it runs
    (reqdir / args.tasks_file).write_text("\n".join(tasks) + "\n")
    n = len(tasks)
    print(f"{n} request files in {reqdir}, listed in {args.tasks_file}")
    if n:
        print(f"Submit with:  sbatch --export=ALL,TASKS={args.tasks_file} jobs/era5_get.sbatch")
    else:
        print("Nothing to do.")


if __name__ == "__main__":
    main()
