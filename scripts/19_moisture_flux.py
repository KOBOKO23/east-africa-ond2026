"""Vertically integrated moisture flux and its convergence over East Africa, October against
November 2026, compared with the wet analogue years, and the moisture budget of Kenya.

Question: did the moisture supply to Kenya change between October and November 2026, from
which direction, and does the change match the rainfall?

Input: processed/moisture/era5_sl_daily_<year>.nc from 04_era5_daily.py (daily means of the
four analyses, 1991 to 2026, August to December), and processed/rainfall/era5_tp_daily_<year>.nc.
  viwve, viwvn  vertical integral of eastward and northward water vapour flux (kg/m/s)
  vimd          vertical integral of the divergence of moisture flux (kg/m2/s);
                convergence = -vimd, shown in mm/day (1 kg/m2 = 1 mm)

Moisture budget, monthly: P - E = -div(Q) - d(TCW)/dt. Over a month the storage term is
small, so moisture flux convergence is close to P - E: where convergence falls, rainfall
minus evaporation falls by about the same amount.

Kenya box (4.7S to 5.0N, 33.9E to 41.9E, as in 14_mjo_composites.py):
- mean convergence (mm/day), from vimd
- moisture flowing in across each side (east, west, south, north), from viwve and viwvn on
  the box edges, as mm/day over the box area; the net of the four is a second, independent
  estimate of the convergence (they differ by the flux divergence numerics at 0.25 deg)

Anomalies from 1991 to 2020; wet analogue years 1994, 1997, 2006, 2015, 2019, 2023 and dry
1991, 2002, 2009, 2018, as in 16_paper_figures.py. A month counts only when every day is present.

Outputs:
  processed/moisture/moisture_budget_kenya.csv   one row per year and month (Oct, Nov)
  processed/moisture/moisture_summary.txt        2026 against the analogue years
  figures/moisture/moisture_flux_oct_nov.png     maps and the Kenya budget

Run:  source env.sh && python3 scripts/19_moisture_flux.py
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import BoundaryNorm
from matplotlib.patches import Rectangle

from ea_ond2026 import config

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAVE_CARTOPY = True
except ImportError:                       # pragma: no cover
    HAVE_CARTOPY = False

BASE = (1991, 2020)
MONTHS = {10: "October", 11: "November"}
WET = (1994, 1997, 2006, 2015, 2019, 2023)
DRY = (1991, 2002, 2009, 2018)
KENYA = (-4.7, 5.0, 33.9, 41.9)           # south, north, west, east
R_EARTH = 6.371e6
PARAMS = {"qu": ("viwve", "p71.162", 162071), "qv": ("viwvn", "p72.162", 162072),
          "vimd": ("vimd", "p84.162", 162084), "tcwv": ("tcwv", "tcwv", 137)}
SIDES = ("east", "west", "south", "north")
C26, CWET, CDRY = "#b2182b", "#2166ac", "#bf812d"


# ---------------------------------------------------------------- data

def _lat_lon(ds):
    lat = "latitude" if "latitude" in ds.dims else "lat"
    lon = "longitude" if "longitude" in ds.dims else "lon"
    return lat, lon


def pick(ds: xr.Dataset, key: str) -> xr.DataArray:
    """A variable by short name, MARS name or GRIB paramId (names differ between cfgrib versions)."""
    names = PARAMS[key]
    for v in ds.data_vars:
        if v in names[:2] or ds[v].attrs.get("GRIB_paramId") == names[2]:
            return ds[v]
    raise KeyError(f"{key}: none of {names} in {list(ds.data_vars)}")


def monthly(files: dict[int, object], months=tuple(MONTHS)) -> xr.Dataset:
    """Monthly means of qu, qv and convergence (mm/day) for the given months, all years."""
    out = []
    for y, f in sorted(files.items()):
        with xr.open_dataset(f) as ds:
            lat, lon = _lat_lon(ds)
            ds = ds.rename({lat: "lat", lon: "lon"}).sortby("lat")
            d = xr.Dataset({"qu": pick(ds, "qu"), "qv": pick(ds, "qv"),
                            "conv": -pick(ds, "vimd") * 86400.0, "tcwv": pick(ds, "tcwv")})
            t = pd.DatetimeIndex(d["time"].values)
            for m in months:
                sel = t.month == m
                ndays = pd.Timestamp(y, m, 1).days_in_month
                if sel.sum() < ndays:
                    continue
                out.append(d.isel(time=np.where(sel)[0]).mean("time").load()
                           .expand_dims(year=[y], month=[m]))
    return xr.combine_by_coords(out)


def kenya_rain(files: dict[int, object], months=tuple(MONTHS)) -> pd.DataFrame:
    """ERA5 monthly mean rainfall (mm/day) over the Kenya box, UTC days."""
    s, n, w, e = KENYA
    rows = []
    for y, f in sorted(files.items()):
        with xr.open_dataset(f) as ds:
            lat, lon = _lat_lon(ds)
            da = ds["tp_utc"].rename({lat: "lat", lon: "lon"}).sortby("lat")
            da = da.sel(lat=slice(s, n), lon=slice(w, e))
            wts = np.cos(np.deg2rad(da["lat"]))
            series = da.weighted(wts).mean(("lat", "lon")).to_pandas()
            for m in months:
                v = series[series.index.month == m]
                if len(v) == pd.Timestamp(y, m, 1).days_in_month:
                    rows.append({"year": y, "month": m, "rain_era5": float(v.mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- budget

def box_mean(da: xr.DataArray, box=KENYA) -> xr.DataArray:
    s, n, w, e = box
    sub = da.sel(lat=slice(s, n), lon=slice(w, e))
    return sub.weighted(np.cos(np.deg2rad(sub["lat"]))).mean(("lat", "lon"))


def boundary_inflow(qu: xr.DataArray, qv: xr.DataArray, box=KENYA) -> dict[str, xr.DataArray]:
    """Moisture entering the box across each side, as mm/day over the box area.

    East side: westward flux (negative qu) enters; west side: eastward flux enters;
    south side: northward flux enters; north side: southward flux enters."""
    s, n, w, e = box
    rad = np.deg2rad
    area = R_EARTH ** 2 * rad(e - w) * (np.sin(rad(n)) - np.sin(rad(s)))   # m2
    lats = qu["lat"].sel(lat=slice(s, n))
    lons = qu["lon"].sel(lon=slice(w, e))
    dy = R_EARTH * rad(float(np.diff(qu["lat"].values[:2])[0]))
    dx = R_EARTH * rad(float(np.diff(qu["lon"].values[:2])[0]))
    at_lon = lambda da, x: da.sel(lon=x, method="nearest").sel(lat=lats)   # noqa: E731
    at_lat = lambda da, y: da.sel(lat=y, method="nearest").sel(lon=lons)   # noqa: E731
    scale = 86400.0 / area                                                  # kg/s -> mm/day
    out = {
        "east": -(at_lon(qu, e) * dy).sum("lat") * scale,
        "west": (at_lon(qu, w) * dy).sum("lat") * scale,
        "south": (at_lat(qv, s) * dx * np.cos(rad(s))).sum("lon") * scale,
        "north": -(at_lat(qv, n) * dx * np.cos(rad(n))).sum("lon") * scale,
    }
    out["net"] = sum(out[k] for k in SIDES)
    return out


def budget_table(mon: xr.Dataset, rain: pd.DataFrame | None) -> pd.DataFrame:
    inflow = boundary_inflow(mon["qu"], mon["qv"])
    conv = box_mean(mon["conv"])
    df = conv.to_dataframe(name="conv").reset_index()[["year", "month", "conv"]]
    if "tcwv" in mon:                      # column water vapour (kg/m2): is moisture available?
        df = df.merge(box_mean(mon["tcwv"]).to_dataframe(name="tcwv").reset_index()[["year", "month", "tcwv"]],
                      on=["year", "month"])
    for k, da in inflow.items():
        df = df.merge(da.to_dataframe(name=f"in_{k}").reset_index()[["year", "month", f"in_{k}"]],
                      on=["year", "month"])
    if rain is not None and len(rain):
        df = df.merge(rain, on=["year", "month"], how="left")
    cols = [c for c in df.columns if c not in ("year", "month")]
    base = df[(df.year >= BASE[0]) & (df.year <= BASE[1])].groupby("month")[cols].mean()
    for c in cols:
        df[f"{c}_anom"] = df[c] - df["month"].map(base[c])
    return df.sort_values(["month", "year"]).reset_index(drop=True)


def anomaly_maps(mon: xr.Dataset) -> dict:
    clim = mon.sel(year=slice(*BASE)).mean("year")
    anom = mon - clim
    out = {"clim": clim}
    if 2026 in anom["year"].values:
        out["2026"] = anom.sel(year=2026)
    wet = [y for y in WET if y in anom["year"].values]
    if wet:
        out["wet"] = anom.sel(year=wet).mean("year")
    return out


def write_summary(df: pd.DataFrame, path) -> str:
    lines = ["Kenya box (4.7S to 5.0N, 33.9E to 41.9E), ERA5, anomalies from 1991 to 2020 (mm/day)",
             "conv: moisture flux convergence (-vimd); in_*: moisture entering across each side;",
             "in_net: sum of the four sides; rain_era5: ERA5 rainfall; tcwv: column water vapour (kg/m2).", ""]
    cols = ["conv_anom", "in_east_anom", "in_west_anom", "in_south_anom", "in_north_anom",
            "in_net_anom"] + [c for c in ("rain_era5_anom", "tcwv_anom") if c in df]
    for m, name in MONTHS.items():
        g = df[df.month == m].set_index("year")
        lines.append(name)
        lines.append("  " + f"{'':12s}" + "".join(f"{c.replace('_anom', ''):>11s}" for c in cols))
        rows = [("2026", g.loc[[2026], cols].mean() if 2026 in g.index else None),
                ("wet mean", g.loc[[y for y in WET if y in g.index], cols].mean()),
                ("dry mean", g.loc[[y for y in DRY if y in g.index], cols].mean())]
        for label, r in rows:
            if r is not None:
                lines.append("  " + f"{label:12s}" + "".join(f"{r[c]:11.2f}" for c in cols))
        mean = df[(df.month == m) & df.year.between(*BASE)]
        lines.append("  " + f"{'clim (abs)':12s}" + "".join(
            f"{mean[c.replace('_anom', '')].mean():11.2f}" for c in cols))
        if "rain_era5_anom" in g:
            ok = g.drop(index=2026, errors="ignore")[["conv_anom", "rain_era5_anom"]].dropna()
            if len(ok) > 5:
                r = np.corrcoef(ok["conv_anom"], ok["rain_era5_anom"])[0, 1]
                lines.append(f"  correlation of convergence and ERA5 rainfall anomalies, {len(ok)} years: {r:.2f}")
        rk = g["conv_anom"].rank(ascending=True)
        if 2026 in rk.index:
            lines.append(f"  2026 convergence rank: {int(rk[2026])} of {len(rk)} (1 = least convergence)")
        lines.append("")
    text = "\n".join(lines)
    path.write_text(text)
    return text


# ---------------------------------------------------------------- figure

def map_axes(fig, spec, cfg):
    d = cfg["domain"]
    if HAVE_CARTOPY:
        ax = fig.add_subplot(spec, projection=ccrs.PlateCarree())
        ax.set_extent([d["west"], d["east"], d["south"], d["north"]], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=3)
        ax.add_feature(cfeature.BORDERS, linewidth=0.3, zorder=3)
        ax.add_feature(cfeature.LAKES, facecolor="none", edgecolor="k", linewidth=0.3, zorder=3)
        ax.set_xticks([25, 35, 45], crs=ccrs.PlateCarree())
        ax.set_yticks([-10, 0, 10], crs=ccrs.PlateCarree())
        ax.set_xticklabels(["25°E", "35°E", "45°E"], fontsize=7)
        ax.set_yticklabels(["10°S", "0°", "10°N"], fontsize=7)
        return ax, {"transform": ccrs.PlateCarree()}
    ax = fig.add_subplot(spec)
    ax.set_xlim(d["west"], d["east"])
    ax.set_ylim(d["south"], d["north"])
    ax.set_aspect("equal")
    return ax, {}


def figure(maps: dict, df: pd.DataFrame, cfg, outfile) -> None:
    levels = [-6, -4, -3, -2, -1, -0.5, 0.5, 1, 2, 3, 4, 6]
    cmap = plt.get_cmap("BrBG", len(levels) + 1)
    norm = BoundaryNorm(levels, cmap.N, extend="both")
    fig = plt.figure(figsize=(11.5, 9.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.95], hspace=0.22, wspace=0.12)
    k = 0
    im = None
    for r, m in enumerate(MONTHS):
        for c, (key, label) in enumerate((("2026", "2026"), ("wet", f"wet analogue years ({len(WET)})"))):
            ax, tr = map_axes(fig, gs[r, c], cfg)
            if key in maps:
                a = maps[key].sel(month=m)
                im = ax.pcolormesh(a["lon"], a["lat"], a["conv"], cmap=cmap, norm=norm,
                                   shading="nearest", zorder=1, **tr)
                st = max(1, int(round(1.5 / float(np.diff(a["lon"].values[:2])[0]))))
                q = a.isel(lat=slice(None, None, st), lon=slice(None, None, st))
                qv = ax.quiver(q["lon"], q["lat"], q["qu"], q["qv"], scale=1500, width=0.004,
                               zorder=4, **tr)
                if r == 0 and c == 0:
                    ax.quiverkey(qv, 0.83, -0.08, 100, "100 kg/m/s", labelpos="E", fontproperties={"size": 7})
            s, n, w, e = KENYA
            ax.add_patch(Rectangle((w, s), e - w, n - s, fill=False, lw=1.0, ec="k", zorder=5, **tr))
            ax.set_title(f"{MONTHS[m]}, {label}", fontsize=8.5)
            ax.text(0.02, 0.98, f"({chr(97 + k)})", transform=ax.transAxes, fontsize=9,
                    fontweight="bold", va="top", zorder=6)
            k += 1
        # budget bars for this month
        ax = fig.add_subplot(gs[r, 2])
        g = df[df.month == m].set_index("year")
        cols = ["in_east_anom", "in_west_anom", "in_south_anom", "in_north_anom", "in_net_anom", "conv_anom"]
        labels = ["East\nin", "West\nin", "South\nin", "North\nin", "Net\nin", "Conver-\ngence"]
        if "rain_era5_anom" in g:
            cols.append("rain_era5_anom")
            labels.append("ERA5\nrain")
        x = np.arange(len(cols))
        groups = [("2026", [2026], C26), ("Wet years", list(WET), CWET), ("Dry years", list(DRY), CDRY)]
        for i, (lab, yrs, col) in enumerate(groups):
            yrs = [y for y in yrs if y in g.index]
            if yrs:
                ax.bar(x + (i - 1) * 0.27, g.loc[yrs, cols].mean().values, width=0.26, color=col, label=lab)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_ylabel("Anomaly over the Kenya box (mm/day)", fontsize=7.5)
        ax.set_title(f"{MONTHS[m]}, Kenya moisture budget", fontsize=8.5)
        ax.text(0.02, 0.98, f"({chr(97 + k)})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")
        k += 1
        if r == 0:
            ax.legend(fontsize=7, frameon=False, loc="upper right")
    if im is not None:
        cax = fig.add_axes([0.14, 0.05, 0.4, 0.015])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.set_label("Moisture flux convergence anomaly (mm/day); arrows: moisture flux anomaly", fontsize=7.5)
        cb.ax.tick_params(labelsize=7)
    fig.suptitle("Vertically integrated moisture flux and its convergence, anomalies from 1991 to 2020 (ERA5)",
                 fontsize=9.5, y=0.985)
    fig.subplots_adjust(left=0.04, right=0.985, top=0.93, bottom=0.11)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=300)
    plt.close(fig)
    print(f"wrote {outfile}")


# ---------------------------------------------------------------- main

def year_files(folder, pattern):
    out = {}
    for f in sorted(folder.glob(pattern)):
        for tok in f.stem.split("_"):
            if tok.isdigit() and len(tok) == 4:
                out[int(tok)] = f
                break
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.parse_args()
    cfg = config.load()
    mdir = config.path(cfg, "processed", "moisture")
    files = year_files(mdir, "era5_sl_daily_*.nc")
    if len(files) < 25:
        print(f"Only {len(files)} years of era5_sl_daily on disk; run 04_era5_daily.py --groups sl")
        return
    mon = monthly(files)
    rain = kenya_rain(year_files(config.path(cfg, "processed", "rainfall"), "era5_tp_daily_*.nc"))
    df = budget_table(mon, rain)
    df.to_csv(mdir / "moisture_budget_kenya.csv", index=False, float_format="%.3f")
    print(write_summary(df, mdir / "moisture_summary.txt"))
    figure(anomaly_maps(mon), df, cfg, config.path(cfg, "figures", "moisture", "moisture_flux_oct_nov.png"))


if __name__ == "__main__":
    main()
