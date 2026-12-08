"""Print what data is on disk and how far 2026 reaches in each dataset.

Run:  source env.sh && python3 scripts/status.py
"""

from __future__ import annotations

import re

from ea_ond2026 import config


def years_in(folder, pattern):
    ys = set()
    for f in folder.glob(pattern):
        m = re.search(r"_((?:19|20)\d{2})\d{4}_", f.stem) or \
            re.search(r"(?<!\d)((?:19|20)\d{2})(?!\d)", f.stem)
        if m:
            ys.add(int(m.group(1)))
    return sorted(ys)


def span(ys):
    if not ys:
        return "none"
    gaps = [y for y in range(ys[0], ys[-1] + 1) if y not in ys]
    s = f"{ys[0]} to {ys[-1]} ({len(ys)} years)"
    return s + (f", missing {gaps[:5]}{'...' if len(gaps) > 5 else ''}" if gaps else "")


def last_date_2026(folder, pattern):
    files = sorted(folder.glob(pattern))
    if not files:
        return "no 2026 file"
    try:
        import xarray as xr
        ends = []
        for f in files:
            with xr.open_dataset(f) as ds:
                ends.append(str(ds["time"].values[-1])[:10])
        return max(ends)
    except Exception as exc:  # noqa: BLE001
        return f"unreadable ({exc.__class__.__name__})"


def west_edge(folder, pattern):
    """Western edge of the grid in the newest matching file, to check the domain."""
    files = sorted(folder.glob(pattern))
    if not files:
        return ""
    try:
        import xarray as xr
        with xr.open_dataset(files[-1]) as ds:
            lon = ds["longitude" if "longitude" in ds.coords else "lon"].values
        res = abs(float(lon[1] - lon[0]))
        return f"{float(lon.min()) - res / 2:.1f}E"
    except Exception as exc:  # noqa: BLE001
        return f"? ({exc.__class__.__name__})"


def grib_west(folder, pattern):
    """Western edge in the newest matching GRIB file (grib_get), to check the domain."""
    import subprocess
    files = sorted(folder.glob(pattern))
    if not files:
        return ""
    try:
        out = subprocess.run(["grib_get", "-w", "count=1", "-p", "longitudeOfFirstGridPointInDegrees",
                              str(files[-1])], capture_output=True, text=True, timeout=60).stdout.split()
        return f"{float(out[0]):.1f}E" if out else "?"
    except Exception:  # noqa: BLE001
        return "?"


def main() -> None:
    cfg = config.load()
    raw = lambda *p: config.path(cfg, "raw", *p)          # noqa: E731
    proc = lambda *p: config.path(cfg, "processed", *p)   # noqa: E731
    nc = lambda f, p: west_edge(f, p)              # noqa: E731
    gb = lambda f, p: grib_west(f, p)              # noqa: E731
    rows = [
        ("KMD stations 2026", "present" if raw("kmd", "kmd_daily_2026.csv").exists() else "missing", "", ""),
        ("CHIRPS v3 final", span(years_in(raw("chirps"), "chirps3_final_*.nc")),
         last_date_2026(raw("chirps"), "chirps3_final_*_2026_ea.nc"), nc(raw("chirps"), "chirps3_final_*.nc")),
        ("CHIRPS v3 prelim", span(years_in(raw("chirps"), "chirps3_prelim_*.nc")),
         last_date_2026(raw("chirps"), "chirps3_prelim_*_2026_ea.nc"), nc(raw("chirps"), "chirps3_prelim_*.nc")),
        ("TAMSAT v3.1 0.25", span(years_in(raw("tamsat"), "tamsat31_p25_*.nc")),
         last_date_2026(raw("tamsat"), "tamsat31_p25_2026_ea.nc"), nc(raw("tamsat"), "tamsat31_p25_*.nc")),
        ("IMERG V07 Late", span(years_in(raw("imerg"), "imerg_late_v07_*.nc")),
         last_date_2026(raw("imerg"), "imerg_late_v07_2026_ea.nc"), nc(raw("imerg"), "imerg_late_v07_*.nc")),
        ("ERA5 GRIB pl", span(years_in(raw("era5", "pl"), "*.grib")), "", gb(raw("era5", "pl"), "*.grib")),
        ("ERA5 GRIB sl", span(years_in(raw("era5", "sl"), "*.grib")), "", gb(raw("era5", "sl"), "*.grib")),
        ("ERA5 GRIB tp", span(years_in(raw("era5", "tp"), "*.grib")), "", gb(raw("era5", "tp"), "*.grib")),
        ("ERA5 monthly SST", span(years_in(raw("era5", "sstm"), "*.grib")), "", ""),
        ("ERA5 MJO u", span(years_in(raw("era5", "mjo_u"), "*.grib")), "", ""),
        ("ERA5 MJO OLR", span(years_in(raw("era5", "mjo_olr"), "*.grib")), "", ""),
        ("ECMWF ext fc", f"{len(list(raw('ecmwf_fc', 'ext').glob('ext_fc_*.grib')))} start dates", "", ""),
        ("ECMWF ext hc", f"{len(list(raw('ecmwf_fc', 'ext').glob('ext_hc_*.grib')))} start dates", "", ""),
        ("ERA5 daily pl", span(years_in(proc("circulation"), "era5_pl_daily_*.nc")),
         last_date_2026(proc("circulation"), "era5_pl_daily_2026.nc"), ""),
        ("ERA5 daily sl", span(years_in(proc("moisture"), "era5_sl_daily_*.nc")),
         last_date_2026(proc("moisture"), "era5_sl_daily_2026.nc"), ""),
        ("ERA5 daily tp", span(years_in(proc("rainfall"), "era5_tp_daily_*.nc")),
         last_date_2026(proc("rainfall"), "era5_tp_daily_2026.nc"), ""),
    ]
    clims = sorted(p.name for p in proc("climatology").glob("*.nc"))
    w = max(len(r[0]) for r in rows)
    west = cfg["domain"]["west"]
    print(f"{'dataset':<{w}}  {'years on disk':<38}  {'2026 reaches':<12}  west edge (domain {west:g}E)")
    for name, s, last, edge in rows:
        flag = ""
        if edge.endswith("E") and abs(float(edge[:-1]) - west) > 0.3 and abs(float(edge[:-1]) - west + 0.125) > 0.3:
            flag = "  <- not the current domain"
        print(f"{name:<{w}}  {s:<38}  {last:<12}  {edge}{flag}")
    print(f"climatologies: {', '.join(clims) if clims else 'none yet'}")


if __name__ == "__main__":
    main()
