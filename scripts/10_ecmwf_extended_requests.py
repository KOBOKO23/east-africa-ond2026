"""MARS requests for ECMWF extended range forecasts (ENS to day 46) and their reforecasts.

(Run dates: odd days of the month. See Streams below.)

What is requested
- Field: total precipitation (228.128), accumulated from the start, every 24 h to day 46
  (step 0 to 1104 h). Daily and weekly totals are differences of these.
- Streams: the extended range ensemble has its own streams since cycle 48r1:
  eefo (forecasts) and eefh (reforecasts). enfo/enfh hold the medium range only.
  Checked with mars list on 8 Dec 2026: eefo runs daily with 1 control + 100 members to
  step 1104; eefh is produced on the odd days of each month, 10 members x 20 years.
- Forecasts: 00 UTC runs on the odd days of each month (the reforecast days),
  1 Sep 2026 to yesterday; rerun later in the season for the remaining dates.
  Control (cf) and all perturbed members (pf).
- Reforecasts (stream eefh): for each forecast date, the same calendar day in each of the
  past 20 years (hdate), control and perturbed members. They give the model's own
  climate for anomalies and terciles, and the hindcast skill.
- Domain as in config/project.yml, on a 0.5 deg grid (weekly verification scale).

Step 1, check first (MARS keywords for the extended range change with model cycles):
  python3 scripts/10_ecmwf_extended_requests.py --probe
  mars $EA_WORK/mars/ext/probe.req > ext_probe.txt 2>&1
  The probe lists, for one odd and one even day in November: forecast members and
  steps (eefo), and reforecast dates and members (eefh). Check the member counts, the
  last step (1104) and that reforecasts exist on the odd day.

Step 2, retrieve:
  python3 scripts/10_ecmwf_extended_requests.py
  sbatch --export=ALL,TASKS=tasks_ext.txt jobs/era5_get.sbatch
  (the same job script runs any task list; GRIB goes to $EA_DATA/raw/ecmwf_fc/ext/)
"""

from __future__ import annotations

import argparse
import datetime as dt

from ea_ond2026 import config

PARAM = "228.128"
LAST_STEP = 1104            # 46 days
GRID = "0.5/0.5"
HYEARS = 20
FC_MEMBERS = "1/to/100"     # perturbed members; confirm with the probe
HC_MEMBERS = "1/to/10"
FIRST = dt.date(2026, 9, 1)
PROBE_DATES = (dt.date(2026, 11, 3), dt.date(2026, 11, 4))   # reforecast day, other day


def run_dates(first: dt.date, last: dt.date) -> list[dt.date]:
    d, out = first, []
    while d <= last:
        if d.day % 2 == 1:                  # odd days: eefh reforecast production days
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def hdates(d: dt.date) -> str:
    ys = []
    for k in range(1, HYEARS + 1):
        y = d.year - k
        day = min(d.day, 28) if d.month == 2 else d.day
        ys.append(dt.date(y, d.month, day))
    return "/".join(f"{x:%Y-%m-%d}" for x in sorted(ys))


def retrieve(kind: str, d: dt.date, area: str, target: str) -> str:
    body = ["class=od", "expver=1", "levtype=sfc", f"param={PARAM}", f"date={d:%Y-%m-%d}",
            "time=00:00", f"step=0/to/{LAST_STEP}/by/24", "type=cf/pf",
            # MARS counts only the control when cf and pf are asked together and then
            # reports the request as failed; --check below counts the fields instead
            "expect=any",
            f"area={area}", f"grid={GRID}", f'target="{target}"']
    if kind == "fc":
        body += ["stream=eefo", f"number={FC_MEMBERS}"]
    else:
        body += ["stream=eefh", f"number={HC_MEMBERS}", f"hdate={hdates(d)}"]
    return "retrieve,\n  " + ",\n  ".join(body) + "\n"


def probe(path) -> None:
    parts = []
    for d in PROBE_DATES:
        for t in ("cf", "pf"):
            parts.append(f"list,\n  class=od, expver=1, stream=eefo, levtype=sfc, param={PARAM},\n"
                         f"  date={d:%Y-%m-%d}, time=00:00, type={t}, step={LAST_STEP},\n  output=table\n")
    d = PROBE_DATES[0]
    for t in ("cf", "pf"):
        parts.append(f"list,\n  class=od, expver=1, stream=eefh, levtype=sfc, param={PARAM},\n"
                     f"  date={d:%Y-%m-%d}, time=00:00, type={t}, step={LAST_STEP},\n  output=table\n")
    path.write_text("\n".join(parts))


def expected_fields(kind: str) -> int:
    steps = LAST_STEP // 24 + 1
    if kind == "fc":
        return (1 + int(FC_MEMBERS.split("/")[-1])) * steps
    return (1 + int(HC_MEMBERS.split("/")[-1])) * HYEARS * steps


def check(folder) -> None:
    """Field count of every file against the expected count (grib_count)."""
    import subprocess
    good, bad = 0, []
    for f in sorted(folder.glob("ext_*_tp_*.grib")):
        kind = f.name.split("_")[1]
        n = subprocess.run(["grib_count", str(f)], capture_output=True, text=True).stdout.strip()
        if n == str(expected_fields(kind)):
            good += 1
        else:
            bad.append((f.name, n, expected_fields(kind)))
    print(f"{good} complete files")
    for name, n, e in bad:
        print(f"INCOMPLETE {name}: {n} fields, expected {e}  (delete it and resubmit)")


def main() -> None:
    cfg = config.load()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--probe", action="store_true", help="write the MARS list request only")
    ap.add_argument("--last", type=dt.date.fromisoformat,
                    default=dt.date.today() - dt.timedelta(days=1))
    ap.add_argument("--no-hindcast", action="store_true")
    ap.add_argument("--check", action="store_true",
                    help="count the fields in every file on disk and list incomplete ones")
    args = ap.parse_args()

    reqdir = config.path(cfg, "work", "mars", "ext")
    reqdir.mkdir(parents=True, exist_ok=True)
    if args.check:
        check(config.path(cfg, "raw", "ecmwf_fc", "ext"))
        return
    if args.probe:
        probe(reqdir / "probe.req")
        print(f"wrote {reqdir / 'probe.req'}\nrun:  mars {reqdir / 'probe.req'} > ext_probe.txt 2>&1")
        return

    out = config.path(cfg, "raw", "ecmwf_fc", "ext")
    out.mkdir(parents=True, exist_ok=True)
    area = config.mars_area(cfg)
    tasks = []
    for d in run_dates(FIRST, args.last):
        for kind in ("fc",) + (() if args.no_hindcast else ("hc",)):
            name = f"ext_{kind}_tp_{d:%Y%m%d}"
            target = out / f"{name}.grib"
            if target.exists() and target.stat().st_size > 0:
                continue
            req = reqdir / f"{name}.req"
            req.write_text(retrieve(kind, d, area, str(target)))
            tasks.append(str(req))
    listing = config.path(cfg, "work", "mars", "requests", "tasks_ext.txt")
    listing.parent.mkdir(parents=True, exist_ok=True)
    listing.write_text("\n".join(tasks) + "\n")
    print(f"{len(tasks)} requests ({len(run_dates(FIRST, args.last))} start dates), listed in {listing.name}")
    if tasks:
        print("Submit with:  sbatch --export=ALL,TASKS=tasks_ext.txt jobs/era5_get.sbatch")


if __name__ == "__main__":
    main()
