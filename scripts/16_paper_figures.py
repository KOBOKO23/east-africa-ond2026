"""Figures for the manuscript, each combining the panels that make one step of the argument.

  fig01_rainfall_2026.png      monthly rainfall tercile category, October and November 2026,
                               for each product, and the agreement of the validation products
  fig02_indian_ocean_sst.png   monthly SST anomalies of the IOD east and west poles and the DMI
                               in 2026 against the wet and dry analogue years, and the November
                               DMI against Kenya November rainfall
  fig03_walker_circulation.png equatorial (5S to 5N) omega anomaly sections for October and
                               November, 2026 and the wet analogue years, and Kenya November
                               rainfall against the position of the anomalous ascent and against
                               500 hPa omega over East Africa
  fig04_mjo.png                RMM phase diagram for October and November 2026, and OND rainfall
                               anomaly by MJO phase (composites and 2026) for four Kenya regions

Analogue years (El Nino or positive IOD years with CHIRPS rainfall, 1991 to 2025):
  wet  1994, 1997, 2006, 2015, 2019, 2023   (Kenya November rainfall above normal)
  dry  1991, 2002, 2009, 2018               (below normal)

Inputs are the outputs of 05, 07, 12, 13, 14 and 15; a figure whose inputs are missing is
skipped with a message. Output: figures/paper/.

Run:  source env.sh && python3 scripts/16_paper_figures.py [--only 1 3]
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
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ea_ond2026 import config

WET = [1994, 1997, 2006, 2015, 2019, 2023]
DRY = [1991, 2002, 2009, 2018]
BASE = (1991, 2020)
C26 = "#b2182b"      # 2026
CWET = "#2166ac"     # wet analogues
CDRY = "#bf812d"     # dry analogues
GREY = "0.65"
PA_S_TO_HPA_DAY = 864.0
MONTH = {6: "June", 7: "July", 8: "August", 9: "September", 10: "October", 11: "November", 12: "December"}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7})


def load_script(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), config.REPO / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def letter(ax, i, x=-0.08, y=1.04):
    ax.text(x, y, f"({'abcdefghijklmnop'[i]})", transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="bottom", ha="right")


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path.name}")


# ---------------------------------------------------------------- figure 1

def fig01(cfg, out):
    m07 = load_script("07_maps_monthly.py")
    products = m07.load_products(cfg)
    if not products:
        print("fig01: no products with 2026 data and climatology; skipped")
        return
    months = [10, 11]
    fields = m07.monthly_fields(cfg, products, set(months))
    names = [n for n in products if any(m in fields[n] for m in months)]
    val_names = [n for n in products if products[n][4] == "validation"]
    st = m07.stations.load()
    nrow = len(names) + 1
    height = 2.75 * nrow + 1.2
    fig = plt.figure(figsize=(6.2, height))
    gs = fig.add_gridspec(nrow, 2, hspace=0.24, wspace=0.08, top=1 - 0.8 / height, bottom=1.05 / height)
    tcm, tnorm = ListedColormap(m07.TERC_COLOURS), BoundaryNorm([-1.5, -0.5, 0.5, 1.5], 3)
    acm, anorm = ListedColormap(m07.AGREE_COLOURS), BoundaryNorm([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], 5)
    grey = ListedColormap([m07.MASK_GREY])
    k = 0
    for i, n in enumerate(names):
        label, _, _, prelim, role = products[n]
        for j, m in enumerate(months):
            ax, tr = m07.panel(fig, gs[i, j], cfg)
            if m in fields[n]:
                _, _, terc, dry = fields[n][m]
                lat, lon = m07.stations.coord_names(terc)
                ax.pcolormesh(dry[lon], dry[lat], dry.where(dry), cmap=grey, shading="auto", **tr)
                ax.pcolormesh(terc[lon], terc[lat], terc, cmap=tcm, norm=tnorm, shading="auto", **tr)
            tag = " (prelim.)" if m in prelim else ""
            ax.set_title(f"{label}, {MONTH[m]} 2026{tag}")
            m07.decorate(ax, tr, st)
            if j:
                ax.set_yticklabels([])
            ax.set_xticklabels([])
            letter(ax, k, x=-0.02, y=1.08)
            k += 1
    for j, m in enumerate(months):
        ax, tr = m07.panel(fig, gs[nrow - 1, j], cfg)
        a, nprod = m07.agreement(fields, val_names, m)
        if a is not None:
            lat, lon = m07.stations.coord_names(a)
            dry = xr.concat([fields[n][m][3] for n in val_names if m in fields[n]], "p").any("p") & a.isnull()
            ax.pcolormesh(dry[lon], dry[lat], dry.where(dry), cmap=grey, shading="auto", **tr)
            ax.pcolormesh(a[lon], a[lat], a, cmap=acm, norm=anorm, shading="auto", **tr)
        ax.set_title(f"Agreement ({nprod} products), {MONTH[m]} 2026")
        m07.decorate(ax, tr, st)
        if j:
            ax.set_yticklabels([])
        letter(ax, k, x=-0.02, y=1.08)
        k += 1
    h1 = [Patch(facecolor=c, edgecolor="0.6", lw=0.4, label=l)
          for c, l in zip(m07.TERC_COLOURS, ["Below normal", "Near normal", "Above normal"])]
    h2 = [Patch(facecolor=c, edgecolor="0.6", lw=0.4, label=l) for c, l in zip(m07.AGREE_COLOURS, m07.AGREE_LABELS)]
    h3 = [Patch(color=m07.MASK_GREY, label=f"Climatological mean below {m07.DRY_MM:.0f} mm"),
          Line2D([], [], marker="^", ls="", color="k", ms=3, label="KMD stations"),
          Line2D([], [], ls="--", color="k", lw=0.6, label="Analysis boxes")]
    fig.legend(handles=h1 + h3, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.012))
    fig.legend(handles=h2, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.03),
               title="Agreement panels", title_fontsize=7)
    fig.suptitle("Monthly rainfall tercile category against 1991 to 2020", y=1 - 0.1 / height, fontsize=10)
    save(fig, out / "fig01_rainfall_2026.png")


# ---------------------------------------------------------------- figure 2

def fig02(cfg, out):
    drv = config.path(cfg, "processed", "drivers")
    f_ix, f_wk = drv / "indices_era5.csv", drv / "walker_indices.csv"
    if not (f_ix.exists() and f_wk.exists()):
        print("fig02: needs indices_era5.csv (13) and walker_indices.csv (15); skipped")
        return
    ix = pd.read_csv(f_ix, index_col=0, parse_dates=True)
    wk = pd.read_csv(f_wk)
    months = list(range(6, 13))
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8), layout="constrained")
    series = [("iod_east", "IOD east pole SST anomaly (K)"), ("iod_west", "IOD west pole SST anomaly (K)"),
              ("dmi", "Dipole Mode Index (K)")]
    for k, (col, lab) in enumerate(series):
        ax = axes.flat[k]
        base = ix[(ix.index.year >= BASE[0]) & (ix.index.year <= BASE[1])]
        sd = base.groupby(base.index.month)[col].std().reindex(months)
        ax.fill_between(months, -sd, sd, color="0.9", lw=0, label="1991 to 2020, plus or minus 1 sd")
        for yrs, c, name in ((WET, CWET, "Wet analogue years"), (DRY, CDRY, "Dry analogue years")):
            sub = ix[ix.index.year.isin(yrs) & ix.index.month.isin(months)]
            for y in yrs:
                one = sub[sub.index.year == y][col]
                ax.plot(one.index.month, one.values, color=c, lw=0.5, alpha=0.45)
            g = sub.groupby(sub.index.month)[col]
            ax.plot(months, g.mean().reindex(months), color=c, lw=1.6, label=f"{name}: mean (thick), each year (thin)")
        y26 = ix[(ix.index.year == 2026)][col]
        y26 = y26[y26.index.month.isin(months)]
        ax.plot(y26.index.month, y26.values, color=C26, lw=2, marker="o", ms=3, label="2026")
        ax.axhline(0, color="0.4", lw=0.5)
        ax.set_xticks(months)
        ax.set_xticklabels([MONTH[m][:3] for m in months])
        ax.set_ylabel(lab)
        letter(ax, k, x=-0.12)
    ax = axes.flat[3]
    nov = ix[ix.index.month == 11]["dmi"]
    nov.index = nov.index.year
    rain = wk[wk["month"].astype(str) == "11"].set_index("year")["kenya_rain_anom"]
    j = pd.concat([nov.rename("dmi"), rain.rename("rain")], axis=1).dropna(subset=["dmi"])
    other = j.drop(WET + DRY + [2026], errors="ignore").dropna()
    ax.scatter(other["dmi"], other["rain"], s=12, color=GREY, label="Other years")
    for yrs, c, name in ((WET, CWET, "Wet analogue years"), (DRY, CDRY, "Dry analogue years")):
        s = j.loc[[y for y in yrs if y in j.index]].dropna()
        ax.scatter(s["dmi"], s["rain"], s=22, color=c, label=name, zorder=3)
        for y, r in s.iterrows():
            ax.annotate(str(y), (r["dmi"], r["rain"]), fontsize=6, xytext=(3, 2), textcoords="offset points")
    if 2026 in j.index:
        ax.axvline(j.loc[2026, "dmi"], color=C26, lw=0.8, ls="--")
        if pd.notna(j.loc[2026, "rain"]):
            ax.scatter(j.loc[2026, "dmi"], j.loc[2026, "rain"], s=40, color=C26, zorder=4, label="2026")
            ax.annotate("2026", (j.loc[2026, "dmi"], j.loc[2026, "rain"]), fontsize=7, color=C26,
                        fontweight="bold", xytext=(-26, 6), textcoords="offset points")
    ax.axhline(0, color="0.4", lw=0.5)
    ax.set_xlabel("November Dipole Mode Index (K)")
    ax.set_ylabel("Kenya November rainfall anomaly, CHIRPS (mm/day)")
    letter(ax, 3, x=-0.12)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle("Indian Ocean Dipole poles in 2026 and in the analogue years (ERA5 SST, anomalies from 1991 to 2020)",
                 fontsize=9)
    save(fig, out / "fig02_indian_ocean_sst.png")


# ---------------------------------------------------------------- figure 3

def fig03(cfg, out):
    drv = config.path(cfg, "processed", "drivers")
    f_in, f_wk = drv / "walker_inputs.nc", drv / "walker_indices.csv"
    if not (f_in.exists() and f_wk.exists()):
        print("fig03: needs walker_inputs.nc and walker_indices.csv (15); skipped")
        return
    w15 = load_script("15_walker.py")
    ds = xr.open_dataset(f_in).load()
    wk = pd.read_csv(f_wk)
    fig = plt.figure(figsize=(7.2, 8.4), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.95])
    lv = np.arange(-8, 8.1, 1)
    cf = None
    k = 0
    for i, (who, years) in enumerate((("2026", [2026]), ("wet analogue years", WET))):
        for j, m in enumerate((10, 11)):
            ax = fig.add_subplot(gs[i, j])
            s = w15.season(ds[["w_eq", "u_eq"]], m)
            an = s - s.sel(year=slice(*BASE)).mean("year")
            yrs = [y for y in years if y in an["year"].values]
            if not yrs:
                ax.set_title(f"{MONTH[m]}, {who}: not available")
                continue
            f = an.sel(year=yrs).mean("year")
            w, lon = w15.lon360(f["w_eq"] * PA_S_TO_HPA_DAY)
            u, _ = w15.lon360(f["u_eq"])
            cf = ax.contourf(w[lon], w["level"], w.transpose("level", lon), levels=lv, cmap="BrBG_r", extend="both")
            cs = ax.contour(u[lon], u["level"], u.transpose("level", lon),
                            levels=[v for v in range(-10, 11) if v], colors="k", linewidths=0.4)
            ax.clabel(cs, fontsize=5, fmt="%d")
            for x in w15.EA_LON:
                ax.axvline(x, color="k", lw=0.7, ls="--")
            ax.set_ylim(1000, 100)
            ax.set_xlim(20, 200)
            ax.set_xticks([30, 60, 90, 120, 150, 180])
            ax.set_xticklabels(["30E", "60E", "90E", "120E", "150E", "180"])
            if j == 0:
                ax.set_ylabel("Pressure (hPa)")
            else:
                ax.set_yticklabels([])
            n = f" ({len(yrs)} years)" if len(yrs) > 1 else ""
            ax.set_title(f"{MONTH[m]}, {who}{n}")
            letter(ax, k, x=-0.02, y=1.03)
            k += 1
    if cf is not None:
        cb = fig.colorbar(cf, ax=fig.axes[:4], location="right", fraction=0.025, pad=0.01)
        cb.set_label("Omega anomaly at 5S to 5N (hPa/day); negative is anomalous ascent")
    t = wk[wk["month"].astype(str) == "11"].set_index("year")
    for j, (col, lab, f) in enumerate((
            ("ascent_anom_lon", "Centre of the anomalous ascent, 20E to 120E (degrees east)", 1.0),
            ("omega500_ea", "500 hPa omega over 5S to 5N, 35E to 50E (hPa/day)", PA_S_TO_HPA_DAY))):
        ax = fig.add_subplot(gs[2, j])
        x, y = t[col] * f, t["kenya_rain_anom"]
        oth = [yy for yy in t.index if yy not in WET + DRY + [2026]]
        ax.scatter(x.loc[oth], y.loc[oth], s=10, color=GREY, label="Other years")
        for yrs, c, name in ((WET, CWET, "Wet analogue years"), (DRY, CDRY, "Dry analogue years")):
            yy = [v for v in yrs if v in t.index]
            ax.scatter(x.loc[yy], y.loc[yy], s=20, color=c, label=name, zorder=3)
            for v in yy:
                if pd.notna(y.get(v)):
                    ax.annotate(str(v), (x[v], y[v]), fontsize=5.5, xytext=(3, 2), textcoords="offset points")
        if 2026 in t.index and pd.notna(y.get(2026)):
            ax.scatter(x[2026], y[2026], s=36, color=C26, zorder=4, label="2026")
            ax.annotate("2026", (x[2026], y[2026]), fontsize=7, color=C26, fontweight="bold",
                        xytext=(-12, 8), textcoords="offset points")
        ok = x.notna() & y.notna() & (x.index != 2026)
        r = x[ok].corr(y[ok])
        ax.axhline(0, color="0.4", lw=0.5)
        ax.set_xlabel(lab)
        ax.set_ylabel("Kenya Nov. rainfall anomaly,\nCHIRPS (mm/day)" if j == 0 else "")
        ax.text(0.97, 0.95, f"r = {r:.2f}, {ok.sum()} years", transform=ax.transAxes, ha="right", va="top", fontsize=7)
        letter(ax, k, x=-0.02, y=1.03)
        k += 1
        if j == 0:
            ax.legend(loc="lower left", frameon=False, fontsize=6)
    fig.suptitle("Equatorial vertical motion and zonal wind anomalies (ERA5, from 1991 to 2020) "
                 "and Kenya November rainfall", fontsize=9)
    fig.text(0.5, -0.01, "Contours: zonal wind anomaly (m/s), negative dashed. Dashed lines: 35E and 50E.",
             ha="center", fontsize=6.5, color="0.3")
    save(fig, out / "fig03_walker_circulation.png")


# ---------------------------------------------------------------- figure 4

def fig04(cfg, out):
    drv = config.path(cfg, "processed", "drivers")
    f_r, f_c = drv / "rmm_era5.csv", drv / "mjo_composites.csv"
    if not (f_r.exists() and f_c.exists()):
        print("fig04: needs rmm_era5.csv (12) and mjo_composites.csv (14); skipped")
        return
    rmm = pd.read_csv(f_r, index_col=0, parse_dates=True)
    comp = pd.read_csv(f_c)
    fig = plt.figure(figsize=(7.2, 7.0), layout="constrained")
    gs = fig.add_gridspec(3, 3, width_ratios=[1.15, 1, 1], height_ratios=[1, 1, 0.28])
    ax = fig.add_subplot(gs[0:2, 0])
    for r in (1,):
        ax.add_patch(plt.Circle((0, 0), r, fill=False, color="0.5", lw=0.6))
    for a in np.arange(0, 360, 45):
        ax.plot([np.cos(np.deg2rad(a)), 4 * np.cos(np.deg2rad(a))],
                [np.sin(np.deg2rad(a)), 4 * np.sin(np.deg2rad(a))], color="0.75", lw=0.5)
    for ph, a in zip(range(1, 9), np.arange(202.5, 562.5, 45)):
        ax.text(3.4 * np.cos(np.deg2rad(a)), 3.4 * np.sin(np.deg2rad(a)), str(ph), ha="center", va="center",
                fontsize=8, color="0.4")
    for lab, (x, y, rot) in {"Western Pacific": (0, 3.75, 0), "Indian Ocean": (0, -3.75, 0),
                             "West. Hem. and Africa": (-3.75, 0, 90), "Maritime Continent": (3.75, 0, 90)}.items():
        ax.text(x, y, lab, ha="center", va="center", fontsize=6, color="0.4", rotation=rot)
    cols = {10: "#4393c3", 11: C26}
    for m, c in cols.items():
        s = rmm.loc[f"2026-{m:02d}-01":f"2026-{m:02d}-{pd.Timestamp(2026, m, 1).days_in_month}"].dropna()
        if len(s):
            ax.plot(s["rmm1"], s["rmm2"], color=c, lw=1.3, label=f"{MONTH[m]} 2026")
            ax.scatter(s["rmm1"].iloc[0], s["rmm2"].iloc[0], s=14, color=c, zorder=3)
            ax.annotate(f"1 {MONTH[m][:3]}", (s["rmm1"].iloc[0], s["rmm2"].iloc[0]), fontsize=6,
                        xytext=(3, 3), textcoords="offset points", color=c)
    ax.set_xlim(-4, 4)
    ax.set_ylim(-4, 4)
    ax.set_aspect("equal")
    ax.set_xlabel("RMM1")
    ax.set_ylabel("RMM2")
    ax.set_title("MJO phase diagram (RMM from ERA5)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=6.5)
    letter(ax, 0, x=-0.14, y=1.03)
    prods = list(dict.fromkeys(comp["product"]))
    marks = ["o", "s", "^", "D"]
    shades = [0.3, 0.55, 0.8, 0.9]
    phases = [f"P{p}" for p in range(1, 9)] + ["weak"]
    regions = [("kenya", "Kenya"), ("highlands", "Central highlands"),
               ("lake_basin", "Lake Victoria basin"), ("coast", "Coast")]
    spots = [gs[0, 1], gs[0, 2], gs[1, 1], gs[1, 2]]
    width = 0.8 / max(len(prods), 1)
    for k, ((reg, rlab), spot) in enumerate(zip(regions, spots), start=1):
        ax = fig.add_subplot(spot)
        for i, p in enumerate(prods):
            t = comp[(comp["product"] == p) & (comp["region"] == reg)].set_index("phase").reindex(phases)
            x = np.arange(len(phases)) + (i - (len(prods) - 1) / 2) * width
            ax.bar(x, t["anom_mm_day"], width, color=str(shades[i]), edgecolor="0.2", lw=0.3, label=p)
            ax.scatter(x, t["anom_2026_mm_day"], marker=marks[i], s=12, facecolor=C26, edgecolor="k",
                       lw=0.3, zorder=4)
            sig = (t["p_value"] < 0.05).values
            yv = t["anom_mm_day"].values
            ax.scatter(x[sig], yv[sig] + np.sign(yv[sig]) * 0.15 * np.nanmax(np.abs(yv)), marker="*",
                       s=10, color="k", zorder=3)
        ax.axhline(0, color="0.3", lw=0.5)
        ax.set_xticks(np.arange(len(phases)))
        ax.set_xticklabels(["1", "2", "3", "4", "5", "6", "7", "8", "W"])
        ax.set_title(rlab)
        if k in (1, 3):
            ax.set_ylabel("OND intraseasonal rainfall anomaly (mm/day)")
        if k in (3, 4):
            ax.set_xlabel("MJO phase (W: weak days)")
        letter(ax, k, x=-0.02, y=1.03)
    leg = fig.add_subplot(gs[2, :])
    leg.axis("off")
    h = [Patch(facecolor=str(shades[i]), edgecolor="0.2", lw=0.3, label=f"{p}, composite") for i, p in enumerate(prods)]
    h += [Line2D([], [], marker=marks[i], ls="", markerfacecolor=C26, markeredgecolor="k", ms=4,
                 label=f"{p}, OND 2026") for i, p in enumerate(prods)]
    h += [Line2D([], [], marker="*", ls="", color="k", ms=5, label="Composite significant at p < 0.05")]
    leg.legend(handles=h, loc="upper center", ncol=3, frameon=False)
    years = comp["years"].iloc[0] if "years" in comp else ""
    fig.suptitle(f"MJO in October and November 2026, and OND intraseasonal rainfall anomaly by MJO phase (composite years {years})",
                 fontsize=9)
    save(fig, out / "fig04_mjo.png")


def main() -> None:
    cfg = config.load()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="+", type=int, default=[1, 2, 3, 4])
    args = ap.parse_args()
    out = config.path(cfg, "figures", "paper")
    for n, f in ((1, fig01), (2, fig02), (3, fig03), (4, fig04)):
        if n in args.only:
            f(cfg, out)


if __name__ == "__main__":
    main()
