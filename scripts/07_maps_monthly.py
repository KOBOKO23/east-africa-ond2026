"""Monthly rainfall maps for 2026 against the 1991 to 2020 climatology.

For each complete 2026 month (Aug to Dec) in CHIRPS v3 final:
  1. percent of the 1991 to 2020 mean, with KMD station percent where normals exist
  2. tercile category (below, near, above normal)
Output: figures/maps/chirps_pct_normal_<YYYY-MM>.png, chirps_tercile_<YYYY-MM>.png

Needs: 05_climatology.py run for CHIRPS.
Run:   source env.sh && python3 scripts/07_maps_monthly.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import BoundaryNorm, ListedColormap

from ea_ond2026 import clim, config, stations

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAVE_CARTOPY = True
except ImportError:
    HAVE_CARTOPY = False

PCT_LEVELS = [0, 25, 50, 75, 90, 110, 125, 150, 200, 300]
PCT_COLOURS = ["#8c510a", "#bf812d", "#dfc27d", "#f6e8c3", "#f5f5f5",
               "#c7eae5", "#80cdc1", "#35978f", "#01665e"]
TERC_COLOURS = ["#bf812d", "#f5f5f5", "#35978f"]


def axes(cfg):
    d = cfg["domain"]
    if HAVE_CARTOPY:
        ax = plt.axes(projection=ccrs.PlateCarree())
        ax.set_extent([d["west"], d["east"], d["south"], d["north"]], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.COASTLINE, linewidth=0.6)
        ax.add_feature(cfeature.BORDERS, linewidth=0.4)
        ax.add_feature(cfeature.LAKES, facecolor="none", edgecolor="k", linewidth=0.3)
        gl = ax.gridlines(draw_labels=True, linewidth=0.2, color="grey")
        gl.top_labels = gl.right_labels = False
        return ax, {"transform": ccrs.PlateCarree()}
    ax = plt.axes()
    ax.set_xlim(d["west"], d["east"])
    ax.set_ylim(d["south"], d["north"])
    ax.set_aspect("equal")
    return ax, {}


def main() -> None:
    cfg = config.load()
    climf = config.path(cfg, "processed", "climatology", "chirps_monthly_stats.nc")
    if not climf.exists():
        print("CHIRPS climatology not built yet (run 05_climatology.py).")
        return
    cs = xr.open_dataset(climf)
    files = sorted(config.path(cfg, "raw", "chirps").glob("chirps3_final_*_2026_ea.nc"))
    if not files:
        print("No CHIRPS 2026 final file yet.")
        return
    ds = xr.open_dataset(files[-1])
    da = ds[list(ds.data_vars)[0]]
    mon = clim.monthly(da, "sum")
    lat, lon = stations.coord_names(da)
    st = stations.load()
    outdir = config.path(cfg, "figures", "maps")
    outdir.mkdir(parents=True, exist_ok=True)

    for t in mon["time"].values:
        tt = np.datetime64(t, "M")
        m = int(str(tt)[5:7])
        label = np.datetime_as_string(tt)
        month_name = ["January", "February", "March", "April", "May", "June", "July",
                      "August", "September", "October", "November", "December"][m - 1]
        val = mon.sel(time=t)
        mean = cs["mean"].sel(month=m)
        pct = (100 * val / mean.where(mean >= 10)).clip(0, 300)   # skip areas with under 10 mm normal
        terc = clim.tercile_class(val, cs["q33"].sel(month=m), cs["q67"].sel(month=m)).where(mean >= 10)

        plt.figure(figsize=(7.2, 8))
        ax, tr = axes(cfg)
        cm = ax.pcolormesh(pct[lon], pct[lat], pct, cmap=ListedColormap(PCT_COLOURS),
                           norm=BoundaryNorm(PCT_LEVELS, len(PCT_COLOURS)), shading="auto", **tr)
        ax.scatter(st["lon"], st["lat"], s=8, c="k", marker="^", **tr)
        plt.colorbar(cm, ax=ax, orientation="horizontal", pad=0.06, shrink=0.85,
                     label="Percent of 1991 to 2020 mean (%)")
        ax.set_title(f"CHIRPS v3 rainfall as percent of the 1991 to 2020 mean, {month_name} 2026", fontsize=10)
        plt.savefig(outdir / f"chirps_pct_normal_{label}.png", dpi=200, bbox_inches="tight")
        plt.close()

        plt.figure(figsize=(7.2, 8))
        ax, tr = axes(cfg)
        cm = ax.pcolormesh(terc[lon], terc[lat], terc, cmap=ListedColormap(TERC_COLOURS),
                           norm=BoundaryNorm([-1.5, -0.5, 0.5, 1.5], 3), shading="auto", **tr)
        ax.scatter(st["lon"], st["lat"], s=8, c="k", marker="^", **tr)
        cb = plt.colorbar(cm, ax=ax, orientation="horizontal", pad=0.06, shrink=0.85, ticks=[-1, 0, 1])
        cb.ax.set_xticklabels(["Below normal", "Near normal", "Above normal"])
        ax.set_title(f"CHIRPS v3 rainfall tercile category against 1991 to 2020, {month_name} 2026", fontsize=10)
        plt.savefig(outdir / f"chirps_tercile_{label}.png", dpi=200, bbox_inches="tight")
        plt.close()
        print(f"{label}: maps written")


if __name__ == "__main__":
    main()
