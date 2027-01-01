"""Robustness of the circulation and moisture results: ERA5 against MERRA-2.

Every circulation and moisture diagnostic of the paper is recomputed from MERRA-2 with the
same code as for ERA5 (15_walker.py and 19_moisture_flux.py), the same base period
(1991 to 2020) and the same analogue years, and the two are reported side by side:

  Walker circulation (October and November)
    ascent_anom_lon   centre of the anomalous ascent, 20E to 120E, 5S to 5N
    dipole_lon        boundary between anomalous ascent and subsidence
    omega500_ea       500 hPa omega over 5S to 5N, 35E to 50E (hPa/day, positive = sinking)
    u850_io           850 hPa zonal wind over 2.5S to 2.5N, 60E to 90E
    for 2026, the wet and the dry analogue years; the November separation of wet and dry
    years (exact rank test); the correlation of each index between the two reanalyses;
    the correlation of each with observed Kenya rainfall (CHIRPS), which is independent
    of both
  Moisture budget over the Kenya box (October and November)
    convergence, inflow across each side, column water vapour, as anomalies

Grids: ERA5 is 0.25 deg and MERRA-2 0.5 deg lat x 0.625 deg lon. Both are compared on the
MERRA-2 grid: ERA5 is averaged conservatively onto it (regrid.conservative; the finer grid
goes to the coarser, nothing is interpolated). The equatorial band fields of 15_walker.py
(u_eq, w_eq, already averaged over 5S to 5N) are averaged in longitude only. The moisture
budget uses, for both, the same box (the MERRA-2 cells whose centres lie in the Kenya box)
and the same finite difference convergence of the column flux, so differences come from
the datasets and not from grid or numerics. ERA5 on its own 0.25 deg grid is reported
beside, to show what resolution alone changes.

Input:  $EA_DATA/raw/merra2/{asm,int,slv}/ (20_merra2_get.py)
        $EA_DATA/processed/drivers/walker_inputs.nc (15_walker.py, ERA5)
        $EA_DATA/processed/moisture/moisture_budget_kenya.csv (19_moisture_flux.py, ERA5)
        $EA_DATA/processed/moisture/era5_sl_daily_*.nc (04_era5_daily.py, for the common grid budget)
Output: $EA_DATA/processed/drivers/walker_inputs_merra2.nc, walker_inputs_era5_merra2grid.nc
        $EA_DATA/processed/drivers/walker_indices_merra2.csv, walker_indices_era5_merra2grid.csv
        $EA_DATA/processed/moisture/era5_moisture_monthly_merra2grid.nc (cache)
        $EA_DATA/processed/moisture/moisture_budget_kenya_common_grid.csv (both datasets)
        $EA_DATA/processed/drivers/robustness_merra2.txt
        figures/drivers/robustness_merra2.png

Run:  source env.sh && python3 scripts/22_robustness_merra2.py [--rebuild-inputs]
      (--rebuild-inputs remakes the MERRA-2 inputs and the ERA5 fields on the MERRA-2 grid)
"""

from __future__ import annotations

import argparse
import importlib.util
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import BoundaryNorm

from ea_ond2026 import config, merra2, regrid

WET = (1994, 1997, 2006, 2015, 2019, 2023)
DRY = (1991, 2002, 2009, 2018)
MONTHS = {10: "October", 11: "November"}
HPA_DAY = 864.0
WALKER_COLS = {"ascent_anom_lon": ("Centre of anomalous ascent", "deg E", 1.0),
               "dipole_lon": ("Ascent to subsidence boundary", "deg E", 1.0),
               "omega500_ea": ("500 hPa omega over East Africa", "hPa/day", HPA_DAY),
               "u850_io": ("850 hPa zonal wind, 60E to 90E", "m/s", 1.0)}
MOIST_COLS = {"conv_anom": "convergence", "in_east_anom": "inflow from east",
              "in_south_anom": "inflow across south", "tcwv_anom": "column water vapour (kg/m2)"}
SMOOTH_DEG = 5.0
C26, CWET, CDRY, COTH = "#b2182b", "#2166ac", "#bf812d", "#9aa5ad"


def load_module(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), config.REPO / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stamp(path):
    m = re.search(r"_(\d{4})(\d{2})\.nc4$", path.name)
    return pd.Timestamp(int(m.group(1)), int(m.group(2)), 1)


def _band(da, s, n):
    da = da.sortby("lat").sel(lat=slice(s, n))
    return da.weighted(np.cos(np.deg2rad(da["lat"]))).mean("lat")


# ---------------------------------------------------------------- MERRA-2 inputs

def walker_inputs(files) -> xr.Dataset:
    """The same fields as 15_walker.build_inputs, from MERRA-2 monthly files."""
    parts = []
    for f in files:
        with xr.open_dataset(f) as ds:
            ds = ds.squeeze("time", drop=True).sortby("lat")
            u, v, w = ds["U"], ds["V"], ds["OMEGA"]
            parts.append(xr.Dataset({
                "u_eq": _band(u, -5, 5), "w_eq": _band(w, -5, 5),
                "w500": w.sel(lev=500.0, drop=True),
                "d200": merra2.divergence(u.sel(lev=200.0, drop=True), v.sel(lev=200.0, drop=True), periodic=True),
                "u850": u.sel(lev=850.0, drop=True),
                "u200": u.sel(lev=200.0, drop=True),
            }).load().expand_dims(time=[stamp(f)]))
    out = xr.concat(parts, "time").sortby("time").rename({"lev": "level"})
    return out


def moisture_monthly(int_files, slv_files) -> xr.Dataset:
    """Monthly qu, qv, convergence (mm/day) and column water vapour, dims (year, month, lat, lon)."""
    slv = {stamp(f): f for f in slv_files}
    out = []
    for f in int_files:
        t = stamp(f)
        with xr.open_dataset(f) as ds:
            ds = ds.squeeze("time", drop=True).sortby("lat")
            qu, qv = ds["UFLXQV"].load(), ds["VFLXQV"].load()
        d = xr.Dataset({"qu": qu, "qv": qv, "conv": -merra2.divergence(qu, qv) * 86400.0})
        if t in slv:
            with xr.open_dataset(slv[t]) as s2:
                d["tcwv"] = s2["TQV"].squeeze("time", drop=True).sortby("lat").load()
        out.append(d.expand_dims(year=[t.year], month=[t.month]))
    return xr.combine_by_coords(out)


# ---------------------------------------------------------------- common grid

def era5_walker_on(era5: xr.Dataset, m2: xr.Dataset) -> xr.Dataset:
    """ERA5 Walker inputs averaged conservatively onto the MERRA-2 grid of m2."""
    lat = np.sort(m2["lat"].values)
    lon = np.sort(m2["lon"].values)
    out = {}
    for k, v in era5.data_vars.items():
        two_d = any(c in v.dims for c in ("lat", "latitude"))
        r = regrid.conservative(v, lat if two_d else None, lon)
        out[k] = r.rename({c: c[:3] for c in ("latitude", "longitude") if c in r.dims})
    return xr.Dataset(out)


def common_box(lat, lon, box):
    """The box as the first and last cell centres of a grid lying inside it."""
    s, n, w, e = box
    la = np.sort(np.asarray(lat)[(np.asarray(lat) >= s) & (np.asarray(lat) <= n)])
    lo = np.sort(np.asarray(lon)[(np.asarray(lon) >= w) & (np.asarray(lon) <= e)])
    return float(la[0]), float(la[-1]), float(lo[0]), float(lo[-1])


def common_budget(mf, mon: xr.Dataset, box) -> pd.DataFrame:
    """Kenya box budget with 19_moisture_flux's box mean and side inflows, on any grid."""
    inflow = mf.boundary_inflow(mon["qu"], mon["qv"], box)
    parts = {"conv": mf.box_mean(mon["conv"], box)}
    for k in ("conv_vimd", "tcwv"):
        if k in mon:
            parts[k] = mf.box_mean(mon[k], box)
    parts.update({f"in_{k}": v for k, v in inflow.items()})
    df = pd.concat({k: v.to_series() for k, v in parts.items()}, axis=1).reset_index()
    cols = [c for c in df.columns if c not in ("year", "month")]
    base = df[(df.year >= 1991) & (df.year <= 2020)].groupby("month")[cols].mean()
    for c in cols:
        df[f"{c}_anom"] = df[c] - df["month"].map(base[c])
    return df.sort_values(["month", "year"]).reset_index(drop=True)


def with_fd_convergence(mon: xr.Dataset) -> xr.Dataset:
    """Convergence of the column flux by the same centred differences for every dataset."""
    out = mon.copy()
    if "conv" in mon:
        out["conv_vimd"] = mon["conv"]
    out["conv"] = -merra2.divergence(mon["qu"], mon["qv"]) * 86400.0
    return out


# ---------------------------------------------------------------- statistics

def exact_rank_p(wet, dry) -> float:
    from scipy.stats import mannwhitneyu
    a, b = np.asarray(wet, float), np.asarray(dry, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    return float(mannwhitneyu(a, b, alternative="two-sided", method="exact").pvalue)


def group_values(t: pd.DataFrame, col: str, f: float) -> dict:
    v = t[col] * f
    return {"2026": v.get(2026, np.nan), "wet": v.reindex(WET).mean(), "dry": v.reindex(DRY).mean(),
            "clim": v.loc[1991:2020].mean(),
            "wet_max": v.reindex(WET).max(), "wet_min": v.reindex(WET).min(),
            "dry_min": v.reindex(DRY).min(), "dry_max": v.reindex(DRY).max()}


def walker_table(walker_mod, ds) -> pd.DataFrame:
    rows = []
    for m in MONTHS:
        t = walker_mod.indices(walker_mod.season(ds, m))
        t.index.name = "year"
        t = t.reset_index()
        t["month"] = m
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def summary(wt: dict, rain: pd.DataFrame | None, budgets: dict, native: dict | None = None) -> str:
    L = ["Robustness of the circulation and moisture results: ERA5 against MERRA-2",
         "Anomalies from 1991 to 2020. Wet years " + ", ".join(map(str, WET)) + "; dry years " + ", ".join(map(str, DRY)) + ".",
         "Both datasets on the MERRA-2 grid (0.5 x 0.625 deg); ERA5 averaged conservatively onto it.", ""]
    for m, name in MONTHS.items():
        L.append(f"{name}: Walker indices (2026 / wet mean / dry mean)")
        for col, (label, unit, f) in WALKER_COLS.items():
            cells = []
            for ds_name, tab in wt.items():
                t = tab[tab["month"] == m].set_index("year")
                g = group_values(t, col, f)
                cells.append(f"{ds_name} {g['2026']:7.1f} / {g['wet']:7.1f} / {g['dry']:7.1f}")
            L.append(f"  {label:34s} ({unit:7s})  " + "   ".join(cells))
        L.append("")
    L.append("November: do wet and dry analogue years separate on the centre of the anomalous ascent?")
    for ds_name, tab in wt.items():
        t = tab[tab["month"] == 11].set_index("year")["ascent_anom_lon"]
        wet, dry = t.reindex(WET), t.reindex(DRY)
        dry26 = pd.concat([dry, t.reindex([2026])])
        L.append(f"  {ds_name:8s} wet years at or west of {wet.max():5.1f}E, dry years at or east of {dry.min():5.1f}E, "
                 f"2026 at {t.get(2026, np.nan):5.1f}E; exact rank test p = {exact_rank_p(wet, dry26):.4f} "
                 f"(2026 as dry), {exact_rank_p(wet, dry):.4f} (without 2026)")
    L.append("")
    if len(wt) == 2:
        (n1, t1), (n2, t2) = wt.items()
        L.append(f"Agreement between the reanalyses, November, 1980 to 2025 (correlation of each index):")
        for col, (label, _, _) in WALKER_COLS.items():
            a = t1[t1["month"] == 11].set_index("year")[col].loc[:2025]
            b = t2[t2["month"] == 11].set_index("year")[col].loc[:2025]
            L.append(f"  {label:34s} r = {a.corr(b):.2f}")
        L.append("")
    if rain is not None:
        L.append("Correlation with observed Kenya rainfall (CHIRPS anomaly), 1991 to 2025:")
        for m, name in MONTHS.items():
            r = rain[str(m)] if str(m) in rain else None
            if r is None:
                continue
            for ds_name, tab in wt.items():
                t = tab[tab["month"] == m].set_index("year")
                vals = ", ".join(f"{c} {t[c].loc[1991:2025].corr(r.loc[1991:2025]):+.2f}" for c in ("ascent_anom_lon", "omega500_ea"))
                L.append(f"  {name:9s} {ds_name:8s} {vals}")
            for ds_name, b in budgets.items():
                c = b[b["month"] == m].set_index("year")["conv_anom"]
                L.append(f"  {name:9s} {ds_name:8s} moisture convergence over Kenya {c.loc[1991:2025].corr(r.loc[1991:2025]):+.2f}")
        L.append("")
    for m, name in MONTHS.items():
        L.append(f"{name}: Kenya moisture budget anomalies, mm/day (2026 / wet mean / dry mean)")
        for col, label in MOIST_COLS.items():
            cells = []
            for ds_name, b in budgets.items():
                t = b[b["month"] == m].set_index("year")
                if col not in t:
                    continue
                cells.append(f"{ds_name} {t[col].get(2026, np.nan):6.2f} / {t[col].reindex(WET).mean():6.2f} / {t[col].reindex(DRY).mean():6.2f}")
            L.append(f"  {label:28s} " + "   ".join(cells))
        L.append("")
    if native:
        L.append("ERA5 on its native 0.25 deg grid, for comparison with the ERA5 rows above (2026 / wet / dry);")
        L.append("the difference is the effect of resolution alone:")
        for m, name in MONTHS.items():
            if "walker" in native:
                t = native["walker"][native["walker"]["month"] == m].set_index("year")
                for col, (label, unit, f) in WALKER_COLS.items():
                    g = group_values(t, col, f)
                    L.append(f"  {name:9s} {label:34s} ({unit:7s}) {g['2026']:7.1f} / {g['wet']:7.1f} / {g['dry']:7.1f}")
            if "budget" in native:
                t = native["budget"][native["budget"]["month"] == m].set_index("year")
                for col, label in MOIST_COLS.items():
                    if col in t:
                        L.append(f"  {name:9s} {label:34s}           {t[col].get(2026, np.nan):7.2f} / "
                                 f"{t[col].reindex(WET).mean():7.2f} / {t[col].reindex(DRY).mean():7.2f}")
        L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------- figure

def section_anom(ds, walker_mod, years):
    s = walker_mod.season(ds, 11)["w_eq"]
    a = s - s.sel(year=slice(*walker_mod.BASE)).mean("year")
    lon = "longitude" if "longitude" in a.dims else "lon"
    a = a.assign_coords({lon: a[lon] % 360}).sortby(lon).sel({lon: slice(20, 180)})
    a = a.sel(year=[y for y in years if y in a["year"].values]).mean("year") * HPA_DAY
    # 5 deg running mean in longitude for display: monthly omega has grid-scale noise
    # (one or two columns wide); the indices use their own 10 deg smoothing
    step = float(np.diff(a[lon].values[:2])[0])
    n = max(1, int(round(SMOOTH_DEG / step)))
    return a.rolling({lon: n}, center=True, min_periods=1).mean(), lon


def figure(inputs: dict, wt: dict, walker_mod, outfile) -> None:
    levels = [-30, -20, -15, -10, -5, -2, 2, 5, 10, 15, 20, 30]
    cmap = plt.get_cmap("BrBG_r", len(levels) + 1)
    norm = BoundaryNorm(levels, cmap.N, extend="both")
    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.9], hspace=0.32, wspace=0.28)
    k = 0
    im = None
    for c, (name, ds) in enumerate(inputs.items()):
        for r, (years, label) in enumerate((([2026], "November 2026"), (WET, "November, wet analogue years"))):
            ax = fig.add_subplot(gs[r, c])
            a, lon = section_anom(ds, walker_mod, years)
            im = ax.pcolormesh(a[lon], a["level"], a.transpose("level", lon), cmap=cmap, norm=norm, shading="nearest")
            for x in (35, 50):
                ax.axvline(x, color="k", lw=0.7, ls="--")
            ax.set_ylim(1000, 100)
            ax.set_yticks([1000, 850, 700, 500, 300, 200, 100])
            ax.tick_params(labelsize=8)
            ax.set_xticks([30, 60, 90, 120, 150, 180])
            ax.set_xticklabels(["30E", "60E", "90E", "120E", "150E", "180"])
            ax.set_ylabel("Pressure (hPa)", fontsize=8)
            ax.set_title(f"({chr(97 + k)}) {label}, {name}", fontsize=9, loc="left")
            k += 1
    cax = fig.add_axes([0.08, 0.075, 0.5, 0.015])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Omega anomaly, 5S to 5N, 5\u00b0 longitude running mean (hPa/day); negative is anomalous ascent",
                 fontsize=8)
    cb.ax.tick_params(labelsize=8)
    names = list(wt)
    if len(names) == 2:
        ax = fig.add_subplot(gs[0, 2])
        a = wt[names[0]].query("month == 11").set_index("year")["ascent_anom_lon"]
        b = wt[names[1]].query("month == 11").set_index("year")["ascent_anom_lon"]
        j = pd.concat([a, b], axis=1, keys=names).dropna()
        col = [C26 if y == 2026 else CWET if y in WET else CDRY if y in DRY else COTH for y in j.index]
        ax.scatter(j[names[0]], j[names[1]], c=col, s=[40 if cc != COTH else 14 for cc in col], edgecolor="k", lw=0.3, zorder=3)
        for y in list(WET) + list(DRY) + [2026]:
            if y in j.index:
                ax.annotate(str(y), (j.loc[y, names[0]], j.loc[y, names[1]]), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
        lo, hi = float(np.nanmin(j.values)) - 3, float(np.nanmax(j.values)) + 3
        ax.plot([lo, hi], [lo, hi], color="k", lw=0.6)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(f"{names[0]} (deg E)", fontsize=8)
        ax.set_ylabel(f"{names[1]} (deg E)", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.set_title("(e) Centre of anomalous ascent, November", fontsize=9, loc="left")
        ax.text(0.04, 0.95, f"r = {j.loc[:2025, names[0]].corr(j.loc[:2025, names[1]]):.2f}, 1980 to 2025", transform=ax.transAxes,
                fontsize=8, va="top")
        ax = fig.add_subplot(gs[1, 2])
        x = np.arange(4)
        for i, (n, hatch) in enumerate(zip(names, ("", "//"))):
            t = wt[n].query("month == 11").set_index("year")
            g = group_values(t, "omega500_ea", HPA_DAY)
            ax.bar(x + (i - 0.5) * 0.38, [g["clim"], g["2026"], g["wet"], g["dry"]], width=0.36,
                   color=["0.75", C26, CWET, CDRY], hatch=hatch, edgecolor="k", lw=0.4, label=n)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(["1991 to 2020\nmean", "2026", "Wet years", "Dry years"], fontsize=8)
        ax.tick_params(labelsize=8)
        ax.set_ylabel("hPa/day; positive is sinking", fontsize=8)
        ax.set_title("(f) 500 hPa omega, East Africa, November", fontsize=9, loc="left")
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(facecolor="white", edgecolor="k", label=names[0]),
                           Patch(facecolor="white", edgecolor="k", hatch="//", label=names[1])], fontsize=7, frameon=False)
    fig.suptitle("Equatorial omega anomaly sections and Indian Ocean Walker circulation indices in ERA5 and MERRA-2 "
                 "on the MERRA-2 grid; sections are anomalies from 1991 to 2020, panel (f) is the full value", fontsize=10)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.92, bottom=0.16)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=300)
    plt.close(fig)
    print(f"wrote {outfile}")


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rebuild-inputs", action="store_true")
    args = ap.parse_args()
    cfg = config.load()
    wk = load_module("15_walker.py")
    mf = load_module("19_moisture_flux.py")
    raw = config.path(cfg, "raw", "merra2")
    drv = config.path(cfg, "processed", "drivers")
    mdir = config.path(cfg, "processed", "moisture")

    asm = sorted((raw / "asm").glob("merra2_asm_*.nc4"))
    if len(asm) < 60:
        print(f"Only {len(asm)} MERRA-2 asm files; run 20_merra2_get.py first.")
        return
    cache = drv / "walker_inputs_merra2.nc"
    if cache.exists() and not args.rebuild_inputs:
        m2 = xr.open_dataset(cache).load()
    else:
        m2 = walker_inputs(asm)
        m2.to_netcdf(cache)
    inputs = {"MERRA-2": m2}
    native = {}
    era5f = drv / "walker_inputs.nc"
    if era5f.exists():
        era5 = xr.open_dataset(era5f).load()
        native["walker"] = walker_table(wk, era5)
        ccache = drv / "walker_inputs_era5_merra2grid.nc"
        if ccache.exists() and not args.rebuild_inputs:
            e5c = xr.open_dataset(ccache).load()
        else:
            e5c = era5_walker_on(era5, m2)
            e5c.to_netcdf(ccache)
        inputs = {"ERA5": e5c, "MERRA-2": m2}
    wt = {n: walker_table(wk, ds) for n, ds in inputs.items()}
    wt["MERRA-2"].to_csv(drv / "walker_indices_merra2.csv", index=False, float_format="%.5g")
    if "ERA5" in wt:
        wt["ERA5"].to_csv(drv / "walker_indices_era5_merra2grid.csv", index=False, float_format="%.5g")

    budgets = {}
    if (mdir / "moisture_budget_kenya.csv").exists():
        native["budget"] = pd.read_csv(mdir / "moisture_budget_kenya.csv")
    ints = sorted((raw / "int").glob("merra2_int_*.nc4"))
    if ints:
        mon_m2 = with_fd_convergence(moisture_monthly(ints, sorted((raw / "slv").glob("merra2_slv_*.nc4"))))
        mons = {"MERRA-2": mon_m2}
        mcache = mdir / "era5_moisture_monthly_merra2grid.nc"
        if mcache.exists() and not args.rebuild_inputs:
            mons["ERA5"] = xr.open_dataset(mcache).load()
        else:
            files = mf.year_files(mdir, "era5_sl_daily_*.nc")
            if len(files) >= 25:
                e5 = mf.monthly(files)
                e5 = regrid.conservative_ds(e5, np.sort(mon_m2["lat"].values), np.sort(mon_m2["lon"].values))
                e5.to_netcdf(mcache)
                mons["ERA5"] = e5
        if "ERA5" in mons:
            mons["ERA5"] = with_fd_convergence(mons["ERA5"])
            a, b = xr.align(mons["ERA5"], mons["MERRA-2"], join="inner")
            mons = {"ERA5": a, "MERRA-2": b}
        box = common_box(mon_m2["lat"].values, mon_m2["lon"].values, mf.KENYA)
        print(f"Kenya box on the MERRA-2 grid, cell centres: {box[0]} to {box[1]}N, {box[2]} to {box[3]}E")
        budgets = {n: common_budget(mf, mon, box) for n, mon in mons.items()}
        pd.concat(budgets, names=["dataset"]).reset_index(level=0).to_csv(
            mdir / "moisture_budget_kenya_common_grid.csv", index=False, float_format="%.3f")

    try:
        rain = wk.kenya_rain(cfg, "CHIRPS v3")
    except Exception as exc:                      # rainfall files missing: report without it
        print(f"CHIRPS Kenya rainfall not read ({exc}); correlations with rainfall skipped")
        rain = None
    text = summary(wt, rain, budgets, native or None)
    (drv / "robustness_merra2.txt").write_text(text + "\n")
    print(text)
    figure(inputs, wt, wk, config.path(cfg, "figures", "drivers", "robustness_merra2.png"))


if __name__ == "__main__":
    main()
