"""SST indices from NOAA ERSSTv5, as a second SST dataset beside ERA5.

ERSSTv5 (Huang et al. 2017) is the SST analysis behind the NOAA CPC Nino indices and the one
Funk et al. (2023) use for East Africa. The same boxes and base period as
13_climate_indices.py are used (Nino3.4, IOD west and east poles, DMI; anomalies from
1991 to 2020), so the two datasets differ only in their SST.

Grids: ERSSTv5 is 2 deg, ERA5 0.25 deg. On native grids the boxes take different cells (an
ERSSTv5 box reaches up to 1 deg past the box edge, an ERA5 box 0.125 deg). For the comparison
ERA5 SST is therefore averaged conservatively onto the ERSSTv5 grid (regrid.conservative),
and both are given the same ocean mask, so the two series are means over exactly the same
cells and differ only through the SST analyses. The native grid comparison is reported too,
to show what resolution alone does.

Input:  $EA_DATA/raw/era5/sstm/*.grib (ERA5 monthly SST, as for 13_climate_indices.py)
        ERSSTv5 monthly means, 2 deg, downloaded once from NOAA PSL to
        $EA_DATA/raw/ersst/sst.mnmean.nc (use --refresh to fetch the latest months)
        $EA_DATA/processed/drivers/indices_era5.csv from 13_climate_indices.py
Output: $EA_DATA/processed/drivers/indices_ersst.csv (ERSSTv5, its own grid and mask)
        $EA_DATA/processed/drivers/era5_sst_ersst_grid.nc (ERA5 SST on the ERSSTv5 grid, cache)
        $EA_DATA/processed/drivers/indices_era5_ersst_grid.csv, indices_ersst_common_mask.csv
        $EA_DATA/processed/drivers/sst_datasets.txt   ERA5 against ERSSTv5: correlation and
            RMS difference 1980 to 2025, the 2026 months side by side, and the November
            analogue year checks in each dataset
        figures/drivers/sst_datasets.png

Run:  source env.sh && python3 scripts/21_ersst_indices.py [--refresh] [--rebuild-era5]
"""

from __future__ import annotations

import argparse
import importlib.util

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from ea_ond2026 import config, regrid

URL = "https://downloads.psl.noaa.gov/Datasets/noaa.ersst.v5/sst.mnmean.nc"
WET = (1994, 1997, 2006, 2015, 2019, 2023)
DRY = (1991, 2002, 2009, 2018)
INDICES = {"nino34": "Ni\u00f1o3.4", "iod_west": "IOD west pole", "iod_east": "IOD east pole", "dmi": "DMI"}
C26, CWET, CDRY = "#b2182b", "#2166ac", "#bf812d"


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, config.REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def download(target, refresh=False):
    if target.exists() and not refresh:
        return
    import requests

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    with requests.get(URL, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.rename(target)


def era5_on_ersst_grid(files, ersst: xr.DataArray) -> xr.DataArray:
    """ERA5 monthly SST averaged conservatively onto the ERSSTv5 grid, one GRIB file at a time."""
    from ea_ond2026.era5 import open_grib

    lat = np.sort(ersst["lat"].values)
    lon = np.sort(ersst["lon"].values)
    parts = []
    for f in files:
        sst = open_grib(f)["sst"].load()
        parts.append(regrid.conservative(sst, lat, lon).rename({"latitude": "lat", "longitude": "lon"})
                     if "latitude" in sst.dims else regrid.conservative(sst, lat, lon))
        print(f"regridded {f.name}", flush=True)
    out = xr.concat(parts, "time").sortby("time")
    _, idx = np.unique(out["time"].values, return_index=True)
    return out.isel(time=idx).drop_vars([c for c in out.coords if c not in ("time", "lat", "lon")])


def common_mask(a: xr.DataArray, b: xr.DataArray) -> xr.DataArray:
    """Cells that are ocean in both datasets (valid in at least 90% of months in each)."""
    a, b = xr.align(a.sortby("lat"), b.sortby("lat"), join="inner")
    return (a.notnull().mean("time") >= 0.9) & (b.notnull().mean("time") >= 0.9)


def compare_table(a: pd.DataFrame, b: pd.DataFrame, first="1980-01-01", last="2025-12-01") -> pd.DataFrame:
    rows = []
    for k in INDICES:
        j = pd.concat([a[k], b[k]], axis=1, keys=["era5", "ersst"]).loc[first:last].dropna()
        rows.append({"index": k, "months": len(j), "r": j["era5"].corr(j["ersst"]),
                     "rms_K": float(np.sqrt(((j["era5"] - j["ersst"]) ** 2).mean())),
                     "mean_diff_K": float((j["ersst"] - j["era5"]).mean())})
    return pd.DataFrame(rows).set_index("index")


def november_checks(df: pd.DataFrame) -> dict:
    """Analogue year tests in one dataset: the east pole rank and the DMI separation."""
    nov = df[df.index.month == 11]
    nov = nov.set_axis(nov.index.year)
    years = sorted(set(WET) | set(DRY) | {2026})
    out = {}
    if 2026 in nov.index:
        e = nov.loc[[y for y in years if y in nov.index], "iod_east"]
        out["east_2026"] = float(e[2026])
        out["east_rank_2026"] = int((e > e[2026]).sum()) + 1          # 1 = warmest
        out["east_n"] = len(e)
        out["dmi_2026"] = float(nov.loc[2026, "dmi"])
    out["dmi_wet_min"] = float(nov.reindex(WET)["dmi"].min())
    out["dmi_dry_max"] = float(nov.reindex(DRY)["dmi"].max())
    out["east_wet_mean"] = float(nov.reindex(WET)["iod_east"].mean())
    return out


def figure(era5: pd.DataFrame, ersst: pd.DataFrame, outfile) -> None:
    months = [6, 7, 8, 9, 10, 11, 12]
    labels = ["Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True)
    for ax, k, letter in zip(axes, ("iod_east", "iod_west", "dmi"), "abc"):
        for df, ls, name in ((era5, "-", "ERA5"), (ersst, "--", "ERSSTv5")):
            def series(year):
                s = df[k]
                return [s.get(pd.Timestamp(year, m, 1), np.nan) for m in months]
            wet = np.nanmean([series(y) for y in WET], axis=0)
            ax.plot(range(len(months)), wet, ls, color=CWET, lw=1.6, label=f"wet years, {name}")
            ax.plot(range(len(months)), series(2026), ls, color=C26, lw=2.2, marker="o", ms=3.5, label=f"2026, {name}")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(range(len(months)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.tick_params(labelsize=8)
        ax.set_title(f"({letter}) {INDICES[k]}", fontsize=9, loc="left")
        ax.set_ylabel("SST anomaly (K)", fontsize=8)
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle("Indian Ocean SST indices in ERA5 and ERSSTv5 on the ERSSTv5 2\u00b0 grid, 2026 and the wet "
                 "analogue years, anomalies from 1991 to 2020", fontsize=9.5)
    fig.tight_layout()
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=300)
    plt.close(fig)
    print(f"wrote {outfile}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refresh", action="store_true", help="download the ERSSTv5 file again")
    ap.add_argument("--rebuild-era5", action="store_true", help="regrid the ERA5 SST again")
    args = ap.parse_args()
    cfg = config.load()
    ci = load_module("13_climate_indices")
    raw = config.path(cfg, "raw", "ersst", "sst.mnmean.nc")
    download(raw, args.refresh)
    sst = xr.open_dataset(raw)["sst"].sel(time=slice("1979-01-01", None)).load().sortby("lat")
    ersst = ci.build(sst)
    out = config.path(cfg, "processed", "drivers")
    out.mkdir(parents=True, exist_ok=True)
    ersst.to_csv(out / "indices_ersst.csv", float_format="%.3f")

    lines = ["SST indices: ERA5 against NOAA ERSSTv5 (same boxes, anomalies from 1991 to 2020)", ""]
    pair = None
    files = sorted(config.path(cfg, "raw", "era5", "sstm").glob("*.grib"))
    cache = out / "era5_sst_ersst_grid.nc"
    if files or cache.exists():
        if cache.exists() and not args.rebuild_era5:
            e5 = xr.open_dataarray(cache).load()
        else:
            e5 = era5_on_ersst_grid(files, sst)
            e5.to_netcdf(cache)
        mask = common_mask(e5, sst)
        e5c, esc = (xr.align(d.sortby("lat"), mask, join="inner")[0].where(mask) for d in (e5, sst))
        pair = (ci.build(e5c), ci.build(esc))
        pair[0].to_csv(out / "indices_era5_ersst_grid.csv", float_format="%.3f")
        pair[1].to_csv(out / "indices_ersst_common_mask.csv", float_format="%.3f")
        lines.append("On the same grid: ERA5 averaged conservatively to the ERSSTv5 2 deg grid, the same")
        lines.append("ocean cells in both. Monthly anomalies 1980 to 2025:")
        lines.append(compare_table(*pair).round(3).to_string())
        lines.append("")

    era5f = out / "indices_era5.csv"
    if era5f.exists():
        native = pd.read_csv(era5f, index_col=0, parse_dates=True)
        lines.append("On native grids (ERA5 0.25 deg from 13_climate_indices.py, ERSSTv5 2 deg), for")
        lines.append("comparison; the difference from the table above is the effect of resolution alone:")
        lines.append(compare_table(native, ersst).round(3).to_string())
        lines.append("")
        if pair is None:
            pair = (native, ersst)
            lines.append("ERA5 GRIB not found: the checks below use native grids.")
    if pair is None:
        print("No ERA5 SST (GRIB or indices_era5.csv); ERSSTv5 indices written alone.")
        return
    era5, ers = pair
    lines.append("2026 (K):")
    side = pd.concat({f"{k}_{n}": d[k] for k in INDICES for n, d in (("era5", era5), ("ersst", ers))}, axis=1)
    lines.append(side.loc["2026-06-01":].round(2).to_string())
    lines.append("\nNovember analogue checks (wet " + ", ".join(map(str, WET)) + "; dry " + ", ".join(map(str, DRY)) + "):")
    for name, df in (("ERA5", era5), ("ERSSTv5", ers)):
        c = november_checks(df)
        if "east_2026" in c:
            lines.append(f"  {name:8s} east pole 2026 {c['east_2026']:+.2f} K, rank {c['east_rank_2026']} of {c['east_n']} "
                         f"(1 = warmest); wet year mean {c['east_wet_mean']:+.2f} K")
            lines.append(f"  {name:8s} DMI 2026 {c['dmi_2026']:+.2f}; lowest wet year {c['dmi_wet_min']:+.2f}; "
                         f"highest dry year {c['dmi_dry_max']:+.2f}")
        else:
            lines.append(f"  {name:8s} November 2026 not in the data yet")
    text = "\n".join(lines)
    (out / "sst_datasets.txt").write_text(text + "\n")
    print(text)
    figure(era5, ers, config.path(cfg, "figures", "drivers", "sst_datasets.png"))


if __name__ == "__main__":
    main()
