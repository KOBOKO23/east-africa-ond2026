"""The Indian Ocean Walker circulation in OND 2026: sections, maps and a shift index.

Data: ERA5 monthly means (02_era5_requests.py, group walker): u, v, omega (w) and
divergence (d) on 12 pressure levels, 40S to 40N, all longitudes, 1 deg, 1980 to 2026.
Anomalies are from 1991 to 2020. The wet comparison years are the strong El Nino plus
positive IOD years with a wet short rains season used by Linus: 1997, 2006, 2015, 2023.

Diagnostics, for October, November, December, the October to November mean (ON, the main
2026 season until December is in ERA5) and the OND mean:
  equatorial section   omega and zonal wind averaged 5S to 5N, pressure x longitude
  maps                 500 hPa omega and 200 hPa divergence, 30S to 30N
  indices, per year 1980 to 2026:
    dipole_lon    longitude where the 500 hPa omega ANOMALY along 5S to 5N turns from
                  rising (west) to sinking (east): the eastern edge of the anomalous
                  Indian Ocean ascent; larger = rising branch further east
    ascent_anom_lon  centre of the anomalous ascent between 20E and 120E
    ascent_lon    centroid longitude of total 500 hPa ascent (omega < 0) over 5S to 5N,
                  40E to 160E. Kept for reference only: in strong El Nino years the
                  Maritime Continent ascent collapses and pulls it west whatever happens
                  near Africa (2026 and 1997 have almost the same value)
    omega500_ea   500 hPa omega over East Africa and the far western Indian Ocean,
                  5S to 5N, 35E to 50E (Pa/s; positive = subsidence)
    div200_ea     200 hPa divergence over 10S to 10N, 35E to 50E (1/s; positive =
                  upper level outflow above ascent)
    u850_io       850 hPa zonal wind over 2.5S to 2.5N, 60E to 90E (m/s; negative =
                  easterly), the index Linus used
  Each index is placed in its 1980 to 2026 distribution (z score from the 1991 to 2020
  mean and standard deviation, and rank), compared with the wet years, and correlated
  with Kenya rainfall, also with Nino3.4 held fixed. Observed rainfall (CHIRPS v3,
  1991 to 2025) is the main comparison; ERA5 rainfall (1980 to 2025) is shown too, but
  its link to ERA5 vertical motion is partly built in by the model.

Output:
  processed/drivers/walker_inputs.nc, walker_indices.csv, walker_summary.txt
  figures/drivers/walker_section.png, walker_maps.png, walker_index_scatter.png

Run:  source env.sh && python3 scripts/15_walker.py [--rebuild-inputs]
"""

from __future__ import annotations

import argparse
import importlib.util
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import BoundaryNorm

from ea_ond2026 import config

BASE = (1991, 2020)
WET_YEARS = [1997, 2006, 2015, 2023]
EA_LON = (35.0, 50.0)
SEASONS = {10: [10], 11: [11], 12: [12], "ON": [10, 11], "OND": [10, 11, 12]}
MONTHS = {10: "October", 11: "November", 12: "December", "ON": "October to November", "OND": "OND"}
MAIN = "ON"      # the main 2026 season until December 2026 is in ERA5
PA_S_TO_HPA_DAY = 864.0      # 1 Pa/s = 864 hPa/day


# ---------------------------------------------------------------- inputs

def _lat(ds):
    return "latitude" if "latitude" in ds.dims else "lat"


def _band(da, s, n):
    lat = _lat(da)
    da = da.sortby(lat).sel({lat: slice(s, n)})
    return da.weighted(np.cos(np.deg2rad(da[lat]))).mean(lat)


def build_inputs(cfg, target):
    from ea_ond2026.era5 import open_grib

    files = sorted(config.path(cfg, "raw", "era5", "walker").glob("era5_walker_*.grib"))
    if not files:
        raise SystemExit("No Walker GRIB yet (02_era5_requests.py --groups walker).")
    eq, maps = [], []
    for f in files:
        ds = open_grib(f)
        ds = ds.drop_vars([v for v in ("number", "step", "valid_time") if v in ds.coords])
        lev = "isobaricInhPa"
        eq.append(xr.Dataset({"u_eq": _band(ds["u"], -5, 5), "w_eq": _band(ds["w"], -5, 5)}).load())
        lat = _lat(ds)
        sub = ds.sortby(lat).sel({lat: slice(-30, 30)})
        maps.append(xr.Dataset({
            "w500": sub["w"].sel({lev: 500}, drop=True),
            "d200": sub["d"].sel({lev: 200}, drop=True),
            "u850": sub["u"].sel({lev: 850}, drop=True),
            "u200": sub["u"].sel({lev: 200}, drop=True),
        }).load())
        print(f"read {f.name}", flush=True)
    out = xr.merge([xr.concat(eq, "time"), xr.concat(maps, "time")])
    _, idx = np.unique(out["time"].values[::-1], return_index=True)
    out = out.isel(time=np.sort(len(out["time"]) - 1 - idx)).sortby("time")
    out = out.rename({"isobaricInhPa": "level"}) if "isobaricInhPa" in out.dims else out
    target.parent.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(target)
    return out


def season(ds: xr.Dataset, key) -> xr.Dataset:
    """One value per year: the mean over the season's months, only years with all of them."""
    months = SEASONS[key]
    s = ds.sel(time=ds["time"].dt.month.isin(months))
    n = s["time"].groupby("time.year").count()
    s = s.groupby("time.year").mean()
    return s.sel(year=n["year"].values[n.values == len(months)])


def clim_anom(s: xr.Dataset):
    b = s.sel(year=slice(*BASE))
    return s - b.mean("year"), b.mean("year"), b.std("year")


# ---------------------------------------------------------------- indices

def lon360(da):
    lon = "longitude" if "longitude" in da.dims else "lon"
    return da.assign_coords({lon: da[lon] % 360}).sortby(lon), lon


def ascent_centroid(w500: xr.DataArray, west=40.0, east=160.0) -> xr.DataArray:
    w, lon = lon360(_band(w500, -5, 5))
    w = w.sel({lon: slice(west, east)})
    up = (-w).clip(min=0)
    return (up * w[lon]).sum(lon) / up.sum(lon)


def box(da, s, n, w, e):
    x, lon = lon360(da)
    return _band(x.sel({lon: slice(w, e)}), s, n).mean(lon)


def anomaly_lons(w500: xr.DataArray, west=20.0, east=160.0, smooth=10) -> pd.DataFrame:
    """Two longitudes from the 500 hPa omega ANOMALY along 5S to 5N (anomaly from the base
    years, smoothed over `smooth` degrees of longitude):
      dipole_lon      first longitude east of the western rising anomaly where the
                      anomaly turns from rising (negative) to sinking (positive), searched
                      from 40E eastward; the boundary between the Indian Ocean rising
                      branch and the sinking branch to its east
      ascent_anom_lon centre of the rising anomaly between 20E and 120E, weighted by it
    """
    w, lon = lon360(_band(w500, -5, 5))
    w = w.sel({lon: slice(west, east)})
    a = w - w.sel(year=slice(*BASE)).mean("year")
    a = a.rolling({lon: smooth}, center=True, min_periods=1).mean()
    out = {"dipole_lon": [], "ascent_anom_lon": []}
    x = a[lon].values
    for y in a["year"].values:
        v = a.sel(year=y).values
        # boundary: first sign change from negative to positive east of 40E, after a
        # rising stretch of at least 10 degrees
        b = np.nan
        start = np.searchsorted(x, 40.0)
        run = 0
        for i in range(start, len(x) - 1):
            run = run + 1 if v[i] < 0 else 0
            if run >= 10 and v[i] < 0 <= v[i + 1]:
                b = x[i] + (x[i + 1] - x[i]) * (-v[i]) / (v[i + 1] - v[i])
                break
        out["dipole_lon"].append(b)
        sel = (x >= 20) & (x <= 120)
        up = np.clip(-v[sel], 0, None)
        out["ascent_anom_lon"].append(float((up * x[sel]).sum() / up.sum()) if up.sum() > 0 else np.nan)
    return pd.DataFrame(out, index=a["year"].values)


def indices(s: xr.Dataset) -> pd.DataFrame:
    an = anomaly_lons(s["w500"])
    return pd.DataFrame({
        "dipole_lon": an["dipole_lon"],
        "ascent_anom_lon": an["ascent_anom_lon"],
        "ascent_lon": ascent_centroid(s["w500"]).to_series(),
        "omega500_ea": box(s["w500"], -5, 5, *EA_LON).to_series(),
        "div200_ea": box(s["d200"], -10, 10, *EA_LON).to_series(),
        "u850_io": box(s["u850"], -2.5, 2.5, 60, 90).to_series(),
    })


RAIN_PRODUCTS = {   # name: (folder key, pattern, variable); CHIRPS is observed, ERA5 is not independent
    "CHIRPS v3": ("raw/chirps", "chirps3_final_*_ea.nc", None),
    "ERA5": ("processed/rainfall", "era5_tp_daily_*.nc", "tp_utc"),
}


def kenya_rain(cfg, product="ERA5") -> pd.DataFrame:
    """Kenya mean daily rainfall anomaly (mm/day) for each season, one column per season key,
    only years with every day of the season (via 14_mjo_composites). For CHIRPS the 2026
    preliminary days fill what the final product does not have yet."""
    spec = importlib.util.spec_from_file_location(
        "mc", config.REPO / "scripts" / "14_mjo_composites.py")
    mc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mc)
    land = xr.open_dataset(config.path(cfg, "processed", "climatology", "chirps_monthly_stats.nc"))[
        "mean"].sel(month=10, drop=True).notnull()
    key, pattern, var = RAIN_PRODUCTS[product]
    folder = config.path(cfg, *key.split("/"))
    df = mc.regional_series(mc.year_files(folder, pattern), var, cfg["domain"], land)["kenya"]
    if product == "CHIRPS v3":
        pre = sorted(folder.glob("chirps3_prelim_*_2026_ea.nc"))
        if pre:
            p = mc.regional_series({2026: pre[-1]}, None, cfg["domain"], land)["kenya"]
            df = pd.concat([df, p[~p.index.isin(df.index)]]).sort_index()
    df = df.dropna()
    cols = {}
    for k, months in SEASONS.items():
        sub = df[df.index.month.isin(months)]
        need = sum(pd.Timestamp(2001, m, 1).days_in_month for m in months)
        full = sub.groupby(sub.index.year).count() >= need
        y = sub.groupby(sub.index.year).mean()[full]
        cols[str(k)] = y - y.loc[BASE[0]:BASE[1]].mean()
    return pd.DataFrame(cols)


def partial_r(x, y, z):
    j = pd.concat([x, y, z], axis=1).dropna()
    a, b, c = (j.iloc[:, i] for i in range(3))
    rxy, rxz, ryz = a.corr(b), a.corr(c), b.corr(c)
    return (rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2)), len(j)


# ---------------------------------------------------------------- figures

def fig_section(s_by, outfile):
    keys = [MAIN, 11]
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), sharex=True, sharey=True, layout="constrained")
    clim_lv = np.arange(-60, 61, 10)
    anom_lv = np.arange(-6, 6.1, 1)
    u_clim = [v for v in range(-20, 21, 5) if v]
    u_anom = [v for v in range(-10, 11, 1) if v]
    cfs = {}
    for j, k in enumerate(keys):
        an, cl, _ = clim_anom(s_by[k][["w_eq", "u_eq"]])
        wet = an.sel(year=[y for y in WET_YEARS if y in an["year"].values]).mean("year")
        rows = [("climatology 1991 to 2020", cl, False),
                ("2026 anomaly", an.sel(year=2026) if 2026 in an["year"] else None, True),
                ("wet El Nino and positive IOD years, anomaly", wet, True)]
        for i, (lab, f, is_anom) in enumerate(rows):
            ax = axes[i, j]
            if f is None:
                ax.set_title(f"{MONTHS[k]}: 2026 not yet complete", fontsize=8)
                continue
            w, lon = lon360(f["w_eq"] * PA_S_TO_HPA_DAY)
            u, _ = lon360(f["u_eq"])
            cfs[i] = ax.contourf(w[lon], w["level"], w.transpose("level", lon),
                                 levels=anom_lv if is_anom else clim_lv, cmap="BrBG_r", extend="both")
            cs = ax.contour(u[lon], u["level"], u.transpose("level", lon),
                            levels=u_anom if is_anom else u_clim, colors="k", linewidths=0.5)
            ax.clabel(cs, fontsize=6, fmt="%d")
            for x in EA_LON:
                ax.axvline(x, color="k", lw=0.8, ls="--")
            ax.set_ylim(1000, 100)
            ax.set_xlim(20, 280)
            ax.set_title(f"{MONTHS[k]}, {lab}", fontsize=8)
            ax.tick_params(labelsize=7)
    if 0 in cfs:
        cb = fig.colorbar(cfs[0], ax=axes[0, :], fraction=0.03, pad=0.01)
        cb.set_label("Omega (hPa/day)", fontsize=7)
        cb.ax.tick_params(labelsize=6)
    anom_cf = cfs.get(1, cfs.get(2))
    if anom_cf is not None:
        cb = fig.colorbar(anom_cf, ax=axes[1:, :], fraction=0.03, pad=0.01)
        cb.set_label("Omega anomaly (hPa/day)", fontsize=7)
        cb.ax.tick_params(labelsize=6)
    for ax in axes[:, 0]:
        ax.set_ylabel("Pressure (hPa)", fontsize=8)
    for ax in axes[-1, :]:
        ax.set_xlabel("Longitude (degrees east)", fontsize=8)
    fig.suptitle("Vertical motion (shading) and zonal wind (contours, m/s; negative dashed) "
                 "averaged over 5S to 5N", fontsize=10)
    fig.text(0.5, -0.01, "Negative omega (green) is ascent. Dashed lines: East Africa, 35E to 50E.",
             ha="center", fontsize=7, color="0.3")
    fig.savefig(outfile, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_maps(s_by, outfile):
    keys = [MAIN, 11]
    proj, tr = {}, {}
    if not os.environ.get("EA_NO_CARTOPY"):
        try:
            import cartopy.crs as ccrs
            proj = {"projection": ccrs.PlateCarree(central_longitude=110)}
            tr = {"transform": ccrs.PlateCarree()}
        except ImportError:
            pass
    fig, axes = plt.subplots(4, 2, figsize=(11, 9.5), subplot_kw=proj)
    for j, k in enumerate(keys):
        an, _, _ = clim_anom(s_by[k][["w500", "d200"]])
        wet = an.sel(year=[y for y in WET_YEARS if y in an["year"].values]).mean("year")
        has26 = 2026 in an["year"].values
        rows = [("500 hPa omega anomaly, 2026", an.sel(year=2026)["w500"] * PA_S_TO_HPA_DAY if has26 else None,
                 np.arange(-30, 31, 5), "hPa/day"),
                ("500 hPa omega anomaly, wet years", wet["w500"] * PA_S_TO_HPA_DAY, np.arange(-30, 31, 5), "hPa/day"),
                ("200 hPa divergence anomaly, 2026", an.sel(year=2026)["d200"] * 1e6 if has26 else None,
                 np.arange(-4, 4.1, 0.5), "10^-6 1/s"),
                ("200 hPa divergence anomaly, wet years", wet["d200"] * 1e6, np.arange(-4, 4.1, 0.5), "10^-6 1/s")]
        for i, (lab, f, levels, unit) in enumerate(rows):
            ax = axes[i, j]
            if f is None:
                ax.set_title(f"{MONTHS[k]}, {lab}: not yet complete", fontsize=8)
                continue
            f, lon = lon360(f)
            f = f.sel({lon: slice(20, 200)})
            cmap = "BrBG_r" if "omega" in lab else "BrBG"
            cf = ax.contourf(f[lon], f[_lat(f)], f, levels=levels, cmap=cmap, extend="both", **tr)
            if tr:
                ax.coastlines(linewidth=0.4)
                ax.set_extent([20, 200, -30, 30], crs=ccrs.PlateCarree())
            ax.set_title(f"{MONTHS[k]}, {lab}", fontsize=8)
            cb = fig.colorbar(cf, ax=ax, fraction=0.025, pad=0.02)
            cb.set_label(unit, fontsize=6)
            cb.ax.tick_params(labelsize=6)
    fig.suptitle("500 hPa vertical motion and 200 hPa divergence anomalies from 1991 to 2020", fontsize=10)
    fig.text(0.5, 0.005, "Green: anomalous ascent (negative omega) and upper level divergence.",
             ha="center", fontsize=7, color="0.3")
    fig.savefig(outfile, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_scatter(tab, outfile):
    t = tab[tab["month"] == MAIN].set_index("year")
    cols = [("dipole_lon", "Longitude where the 500 hPa omega anomaly turns from rising to sinking, 5S to 5N (degrees east)"),
            ("omega500_ea", "500 hPa omega over 5S to 5N, 35E to 50E (hPa/day)")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (c, lab) in zip(axes, cols):
        x = t[c] * (PA_S_TO_HPA_DAY if c == "omega500_ea" else 1)
        y = t["kenya_rain_anom"]
        ok = x.notna() & y.notna()
        ax.scatter(x[ok], y[ok], s=14, color="0.6", zorder=2)
        for yr in WET_YEARS:
            if yr in t.index and ok.get(yr, False):
                ax.scatter(x[yr], y[yr], s=22, color="0.2", zorder=3)
                ax.annotate(str(yr), (x[yr], y[yr]), fontsize=6, xytext=(3, 3), textcoords="offset points")
        if 2026 in t.index and pd.notna(x.get(2026)):
            y26 = y.get(2026)
            ax.axvline(x[2026], color="#2166ac", lw=0.8, ls="--")
            if pd.notna(y26):
                ax.scatter(x[2026], y26, s=40, color="#2166ac", zorder=4)
            ax.annotate("2026", (x[2026], y26 if pd.notna(y26) else 0), fontsize=7, color="#2166ac",
                        fontweight="bold", xytext=(6, -12), textcoords="offset points")
        r = x[ok].corr(y[ok])
        ax.set_xlabel(lab, fontsize=7)
        ax.set_ylabel(f"Kenya rainfall anomaly, {MONTHS[MAIN]}, CHIRPS v3 (mm/day)", fontsize=7)
        ax.set_title(f"r = {r:.2f}, {ok.sum()} years", fontsize=8)
        ax.axhline(0, color="0.4", lw=0.5)
        ax.tick_params(labelsize=7)
    fig.suptitle(f"Kenya rainfall against Walker circulation indices, {MONTHS[MAIN]}, 1980 to 2026",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(outfile, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- main

def main() -> None:
    cfg = config.load()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rebuild-inputs", action="store_true")
    args = ap.parse_args()
    out = config.path(cfg, "processed", "drivers")
    inp = out / "walker_inputs.nc"
    ds = xr.open_dataset(inp).load() if inp.exists() and not args.rebuild_inputs else build_inputs(cfg, inp)

    s_by = {k: season(ds, k) for k in MONTHS}
    rains = {p: kenya_rain(cfg, p) for p in RAIN_PRODUCTS}
    rain = rains["CHIRPS v3"]
    nino = None
    idxf = out / "indices_era5.csv"
    if idxf.exists():
        ix = pd.read_csv(idxf, index_col=0, parse_dates=True)
        nino = {}
        for key, months in SEASONS.items():
            sub = ix[ix.index.month.isin(months)]
            n = sub.groupby(sub.index.year)["nino34"].count()
            nino[str(key)] = sub.groupby(sub.index.year)["nino34"].mean()[n == len(months)]

    rows = []
    for k, s in s_by.items():
        t = indices(s)
        t.index.name = "year"
        t = t.reset_index()
        t["month"] = str(k)
        for p, r in rains.items():
            col = "kenya_rain_anom" if p == "CHIRPS v3" else "kenya_rain_anom_era5"
            t[col] = t["year"].map(r[str(k)]) if str(k) in r else np.nan
        rows.append(t)
    tab = pd.concat(rows, ignore_index=True)
    tab.to_csv(out / "walker_indices.csv", index=False, float_format="%.5g")

    lines = [f"Walker circulation indices, ERA5, anomalies and z scores from {BASE[0]} to {BASE[1]}",
             f"wet El Nino + positive IOD years: {WET_YEARS}", ""]
    units = {"dipole_lon": ("deg E", 1), "ascent_anom_lon": ("deg E", 1),
             "ascent_lon": ("deg E", 1), "omega500_ea": ("hPa/day", PA_S_TO_HPA_DAY),
             "div200_ea": ("1e-6/s", 1e6), "u850_io": ("m/s", 1)}
    for k in MONTHS:
        t = tab[tab["month"] == str(k)].set_index("year")
        if 2026 not in t.index:
            lines.append(f"{MONTHS[k]}: 2026 not complete")
            continue
        lines.append(f"{MONTHS[k]}:")
        for c, (u, f) in units.items():
            v = t[c] * f
            b = v.loc[BASE[0]:BASE[1]]
            z = (v[2026] - b.mean()) / b.std()
            rank = int((v > v[2026]).sum()) + 1
            wet = v.reindex(WET_YEARS).mean()
            lines.append(f"  {c:12s} 2026 {v[2026]:8.2f} {u:8s} clim {b.mean():8.2f}  sd {b.std():6.2f}  "
                         f"z {z:+5.2f}  rank {rank:2d} of {v.notna().sum()} (1 = highest)  wet years {wet:8.2f}")
    for key in ("OND", MAIN):
      for p, col in (("CHIRPS v3, observed", "kenya_rain_anom"), ("ERA5, same model", "kenya_rain_anom_era5")):
        t = tab[tab["month"] == str(key)].set_index("year")
        lines.append(f"\nCorrelation with Kenya rainfall ({p}), {MONTHS[key]}, 2026 excluded:")
        for c in units:
            x, y = t[c].drop(2026, errors="ignore"), t[col].drop(2026, errors="ignore")
            ok = x.notna() & y.notna()
            r = x[ok].corr(y[ok])
            msg = f"  {c:12s} r = {r:+.2f} ({ok.sum()} years)"
            if nino is not None:
                pr, n = partial_r(x, y, nino[str(key)].drop(2026, errors="ignore"))
                msg += f", with Nino3.4 held fixed r = {pr:+.2f} ({n} years)"
            lines.append(msg)
    text = "\n".join(lines)
    (out / "walker_summary.txt").write_text(text + "\n")
    print(text)

    figdir = config.path(cfg, "figures", "drivers")
    figdir.mkdir(parents=True, exist_ok=True)
    fig_section(s_by, figdir / "walker_section.png")
    fig_maps(s_by, figdir / "walker_maps.png")
    fig_scatter(tab, figdir / "walker_index_scatter.png")
    print("wrote figures/drivers/walker_section.png, walker_maps.png, walker_index_scatter.png")


if __name__ == "__main__":
    main()
