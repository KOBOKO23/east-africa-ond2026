"""Monthly rainfall maps for 2026, every product on one page, and where products agree.

Products (each shown when its 2026 data and its climatology are on disk):
  CHIRPS v3   final where out, otherwise preliminary (marked)   baseline 1991 to 2020
  TAMSAT v3.1                                                    baseline 1991 to 2020
  IMERG V07 Late                                                 baseline 2001 to 2020
  ERA5 (00 to 24 UTC days)                                       baseline 1991 to 2020
All on the common 0.25 deg grid (regrid.to_p25), monthly totals of complete months only.

Masking: where the climatological mean for the month is below DRY_MM (30 mm, about
1 mm/day) the month is climatologically dry; percent of normal and terciles mean little
there, so those cells are drawn in grey, distinct from the near normal class.

Figures in figures/maps/:
  rain_tercile_panels.png    tercile category, product x month (main figure)
  rain_pct_normal_panels.png percent of normal, product x month (supplement)
  rain_agreement.png         per month, agreement of the validation products
                             (TAMSAT, IMERG, ERA5) on the tercile category
CHIRPS is a consistency product (it includes Kenyan station reports) and is left out of
the agreement map.

Run:  source env.sh && python3 scripts/07_maps_monthly.py [--months 10 11 12]
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch, Rectangle

from ea_ond2026 import clim, config, regrid, stations

HAVE_CARTOPY = False
if not os.environ.get("EA_NO_CARTOPY"):
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        HAVE_CARTOPY = True
    except ImportError:
        pass

DRY_MM = 30.0
MASK_GREY = "#bdbdbd"
WATER = "#dfe9f2"           # sea and lakes, so white always means data
PCT_LEVELS = [0, 25, 50, 75, 90, 110, 125, 150, 200, 300]
PCT_COLOURS = ["#8c510a", "#bf812d", "#dfc27d", "#f6e8c3", "#f5f5f5",
               "#c7eae5", "#80cdc1", "#35978f", "#01665e"]
TERC_COLOURS = ["#bf812d", "#f5f5f5", "#35978f"]
AGREE_COLOURS = ["#8c510a", "#dfc27d", "#ffffff", "#80cdc1", "#01665e"]
AGREE_LABELS = ["All below normal", "Most below normal", "No agreement",
                "Most above normal", "All above normal"]
BOXES = [  # analysis boxes shared with Linus: (south, north, west, east)
    (-12.0, 15.0, 24.0, 52.0),
    (-12.0, 18.0, 22.0, 52.0),
]
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


# ---------------------------------------------------------------- data

def _first_var(ds, prefer=None):
    if prefer and prefer in ds:
        return ds[prefer]
    return ds[list(ds.data_vars)[0]]


def latest_wins(files, prefer=None):
    """Join daily files in order; where days repeat, the later file wins."""
    das = [_first_var(xr.open_dataset(f), prefer) for f in files]
    if not das:
        return None
    da = xr.concat(das, dim="time")
    t = pd.Index(da["time"].values)
    keep = pd.Series(np.arange(len(t)), index=t).groupby(level=0).last().sort_index().values
    return da.isel(time=keep)


def load_products(cfg):
    """{name: (label, daily 2026 DataArray, climatology Dataset, set of preliminary months, role)}"""
    raw = lambda *p: config.path(cfg, "raw", *p)                       # noqa: E731
    climdir = config.path(cfg, "processed", "climatology")
    out = {}

    def add(name, label, daily, climfile, role, prelim_months=()):
        if daily is None or not (climdir / climfile).exists():
            print(f"{label}: {'no 2026 data' if daily is None else 'no climatology'}, skipped")
            return
        out[name] = (label, daily, xr.open_dataset(climdir / climfile), set(prelim_months), role)

    final = sorted(raw("chirps").glob("chirps3_final_*_2026_ea.nc"))
    prelim = sorted(raw("chirps").glob("chirps3_prelim_*_2026_ea.nc"))
    ch = latest_wins(prelim + final)
    prelim_months = set()
    if ch is not None and final:
        last_final = pd.Timestamp(xr.open_dataset(final[-1])["time"].values[-1])
        prelim_months = {m for m in range(1, 13) if pd.Timestamp(2026, m, 1) > last_final}
    elif ch is not None:
        prelim_months = set(range(1, 13))
    add("chirps", "CHIRPS v3", ch, "chirps_monthly_stats.nc", "consistency", prelim_months)
    add("tamsat", "TAMSAT v3.1", latest_wins(sorted(raw("tamsat").glob("tamsat31_p25_2026_ea.nc"))),
        "tamsat_monthly_stats.nc", "validation")
    add("imerg", "IMERG V07 Late", latest_wins(sorted(raw("imerg").glob("imerg_late_v07_2026_ea.nc"))),
        "imerg_monthly_stats_2001-2020.nc", "validation")
    e5 = config.path(cfg, "processed", "rainfall", "era5_tp_daily_2026.nc")
    add("era5", "ERA5", latest_wins([e5], "tp_utc") if e5.exists() else None,
        "era5_tp_monthly_stats.nc", "validation")
    return out


def monthly_fields(cfg, products, months):
    """{name: {month: (total, pct, tercile, dry mask)}} on the common grid."""
    res = {}
    for name, (label, daily, cs, _, _) in products.items():
        mon = clim.monthly(regrid.to_p25(daily, cfg["domain"]), "sum")
        res[name] = {}
        for t in mon["time"].values:
            m = pd.Timestamp(t).month
            if m not in months:
                continue
            val = mon.sel(time=t, drop=True)
            mean = cs["mean"].sel(month=m, drop=True).reindex_like(val, method="nearest", tolerance=1e-3)
            q33 = cs["q33"].sel(month=m, drop=True).reindex_like(val, method="nearest", tolerance=1e-3)
            q67 = cs["q67"].sel(month=m, drop=True).reindex_like(val, method="nearest", tolerance=1e-3)
            dry = (mean < DRY_MM) & val.notnull()
            wet = mean >= DRY_MM
            pct = (100 * val / mean).where(wet).clip(0, 300)
            terc = clim.tercile_class(val, q33, q67).where(wet & val.notnull())
            res[name][m] = (val, pct, terc, dry)
    return res


def agreement(fields, names, m):
    """-2 all below, -1 most below, 0 no agreement, 1 most above, 2 all above (validation products)."""
    tercs = [fields[n][m][2] for n in names if m in fields[n]]
    if len(tercs) < 2:
        return None, 0
    stack = xr.concat(tercs, dim="p")
    n = stack.notnull().sum("p")
    below = (stack == -1).sum("p")
    above = (stack == 1).sum("p")
    out = xr.zeros_like(n, dtype=float)
    out = xr.where(below > n / 2, -1.0, out)
    out = xr.where(above > n / 2, 1.0, out)
    out = xr.where((below == n) & (n >= 2), -2.0, out)
    out = xr.where((above == n) & (n >= 2), 2.0, out)
    return out.where(n >= 2), len(tercs)


# ---------------------------------------------------------------- drawing

def panel(fig, spec, cfg):
    d = cfg["domain"]
    if HAVE_CARTOPY:
        ax = fig.add_subplot(spec, projection=ccrs.PlateCarree())
        ax.set_extent([d["west"], d["east"], d["south"], d["north"]], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.OCEAN, facecolor=WATER, zorder=0)
        ax.add_feature(cfeature.LAKES, facecolor=WATER, edgecolor="k", linewidth=0.3, zorder=2)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=3)
        ax.add_feature(cfeature.BORDERS, linewidth=0.3, zorder=3)
        tr = {"transform": ccrs.PlateCarree()}
    else:
        ax = fig.add_subplot(spec)
        ax.set_xlim(d["west"], d["east"])
        ax.set_ylim(d["south"], d["north"])
        ax.set_aspect("equal")
        tr = {}
    ax.set_xticks([25, 35, 45], crs=ccrs.PlateCarree()) if HAVE_CARTOPY else ax.set_xticks([25, 35, 45])
    ax.set_yticks([-10, 0, 10], crs=ccrs.PlateCarree()) if HAVE_CARTOPY else ax.set_yticks([-10, 0, 10])
    ax.set_xticklabels(["25°E", "35°E", "45°E"], fontsize=7)
    ax.set_yticklabels(["10°S", "0°", "10°N"], fontsize=7)
    return ax, tr


def decorate(ax, tr, st):
    for s, n, w, e in BOXES:
        ax.add_patch(Rectangle((w, s), e - w, n - s, fill=False, lw=0.6, ls="--", ec="k", zorder=3, **tr))
    ax.scatter(st["lon"], st["lat"], s=4, c="k", marker="^", linewidths=0, zorder=4, **tr)


def draw_grid(cfg, products, fields, months, kind, outfile, st):
    names = [n for n in products if any(m in fields[n] for m in months)]
    if not names:
        print(f"{outfile.name}: no complete months yet")
        return
    cols = [m for m in months if any(m in fields[n] for n in names)]
    fig = plt.figure(figsize=(2.6 * len(cols) + 0.6, 2.9 * len(names) + 1.3))
    gs = fig.add_gridspec(len(names), len(cols), hspace=0.18, wspace=0.06,
                          top=1 - 0.55 / fig.get_figheight(), bottom=1.0 / fig.get_figheight())
    if kind == "tercile":
        cmap, norm = ListedColormap(TERC_COLOURS), BoundaryNorm([-1.5, -0.5, 0.5, 1.5], 3)
    else:
        cmap, norm = ListedColormap(PCT_COLOURS), BoundaryNorm(PCT_LEVELS, len(PCT_COLOURS))
    grey = ListedColormap([MASK_GREY])
    cm = None
    for i, n in enumerate(names):
        label, _, _, prelim, _ = products[n]
        for j, m in enumerate(cols):
            ax, tr = panel(fig, gs[i, j], cfg)
            if m in fields[n]:
                val, pct, terc, dry = fields[n][m]
                lat, lon = stations.coord_names(val)
                ax.pcolormesh(dry[lon], dry[lat], dry.where(dry), cmap=grey, shading="auto", **tr)
                f = terc if kind == "tercile" else pct
                cm = ax.pcolormesh(f[lon], f[lat], f, cmap=cmap, norm=norm, shading="auto", **tr)
                tag = " (prelim.)" if m in prelim else ""
                ax.set_title(f"{label}, {MONTHS[m - 1]} 2026{tag}", fontsize=8)
            else:
                ax.set_title(f"{label}, {MONTHS[m - 1]} 2026: not yet available", fontsize=7, color="0.4")
            decorate(ax, tr, st)
            if j:
                ax.set_yticklabels([])
            if i < len(names) - 1:
                ax.set_xticklabels([])
    title = ("Monthly rainfall tercile category against the climatology" if kind == "tercile"
             else "Monthly rainfall as percent of the climatological mean")
    fig.suptitle(title, fontsize=11, y=1 - 0.15 / fig.get_figheight())
    cax = fig.add_axes([0.1, 0.5 / fig.get_figheight(), 0.58, 0.12 / fig.get_figheight()])
    if kind == "tercile":
        cb = fig.colorbar(cm, cax=cax, orientation="horizontal", ticks=[-1, 0, 1])
        cb.ax.set_xticklabels(["Below normal", "Near normal", "Above normal"], fontsize=8)
    else:
        cb = fig.colorbar(cm, cax=cax, orientation="horizontal")
        cb.set_label("Percent of the climatological mean (%)", fontsize=8)
        cb.ax.tick_params(labelsize=7)
    fig.legend(handles=[Patch(color=MASK_GREY, label=f"Climatological mean\nbelow {DRY_MM:.0f} mm")],
               loc="center left", bbox_to_anchor=(0.72, 0.56 / fig.get_figheight()), frameon=False, fontsize=7)
    fig.savefig(outfile, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {outfile.name}: {', '.join(products[n][0] for n in names)} x "
          f"{', '.join(MONTHS[m - 1][:3] for m in cols)}")


def draw_agreement(cfg, products, fields, months, outfile, st):
    val_names = [n for n in products if products[n][4] == "validation"]
    maps = {m: agreement(fields, val_names, m) for m in months}
    dry = {m: xr.concat([fields[n][m][3] for n in val_names if m in fields[n]], dim="p").any("p")
           for m in months if any(m in fields[n] for n in val_names)}
    maps = {m: v for m, v in maps.items() if v[0] is not None}
    if not maps:
        print(f"{outfile.name}: fewer than two validation products for any month yet")
        return
    cols = sorted(maps)
    fig = plt.figure(figsize=(2.6 * len(cols) + 0.6, 4.3))
    gs = fig.add_gridspec(1, len(cols), wspace=0.06)
    cmap, norm = ListedColormap(AGREE_COLOURS), BoundaryNorm([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], 5)
    for j, m in enumerate(cols):
        ax, tr = panel(fig, gs[0, j], cfg)
        a, k = maps[m]
        lat, lon = stations.coord_names(a)
        dm = dry[m] & a.isnull()
        ax.pcolormesh(dm[lon], dm[lat], dm.where(dm), cmap=ListedColormap([MASK_GREY]), shading="auto", **tr)
        ax.pcolormesh(a[lon], a[lat], a, cmap=cmap, norm=norm, shading="auto", **tr)
        ax.set_title(f"{MONTHS[m - 1]} 2026 ({k} products)", fontsize=8)
        decorate(ax, tr, st)
        if j:
            ax.set_yticklabels([])
    fig.suptitle("Agreement of the validation products on the monthly rainfall tercile category",
                 fontsize=10, y=1.0)
    fig.legend(handles=[Patch(facecolor=c, edgecolor="0.6", lw=0.5, label=l)
                        for c, l in zip(AGREE_COLOURS, AGREE_LABELS)]
               + [Patch(color=MASK_GREY, label=f"Climatological mean below {DRY_MM:.0f} mm")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04), frameon=False, fontsize=7)
    fig.savefig(outfile, dpi=200, bbox_inches="tight")
    plt.close(fig)
    used = ", ".join(products[n][0] for n in val_names)
    print(f"wrote {outfile.name}: {used}")


def main() -> None:
    cfg = config.load()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--months", nargs="+", type=int, default=list(cfg["season"]["core_months"]))
    args = ap.parse_args()
    products = load_products(cfg)
    if not products:
        print("No product with both 2026 data and a climatology yet (run 05_climatology.py).")
        return
    fields = monthly_fields(cfg, products, set(args.months))
    st = stations.load()
    outdir = config.path(cfg, "figures", "maps")
    outdir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.months == list(cfg["season"]["core_months"]) else \
        "_" + "-".join(f"{m:02d}" for m in args.months)
    draw_grid(cfg, products, fields, args.months, "tercile", outdir / f"rain_tercile_panels{suffix}.png", st)
    draw_grid(cfg, products, fields, args.months, "pct", outdir / f"rain_pct_normal_panels{suffix}.png", st)
    draw_agreement(cfg, products, fields, args.months, outdir / f"rain_agreement{suffix}.png", st)


if __name__ == "__main__":
    main()
