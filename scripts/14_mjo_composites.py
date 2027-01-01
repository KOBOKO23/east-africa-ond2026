"""Rainfall over Kenya by MJO phase in OND: the long-term composites, and 2026 against them.

For each product (CHIRPS v3, TAMSAT v3.1, ERA5; IMERG when on disk) and each region:
  - daily area mean rainfall, UTC days, on the common 0.25 deg grid, land only
  - anomaly from the smoothed day-of-year climatology of the base years (31 day running
    mean, not wrapped across the gap between seasons)
  - intraseasonal anomaly: each year's own OND mean anomaly is removed (per region), so
    that wet or dry seasons as a whole (for example El Nino years, when the MJO favours
    phases 1 to 3) do not enter the phase composites; the composites then describe the
    MJO's effect within a season. The composites of the full anomaly (seasonal mean kept)
    are written too, for comparison.
  - mean anomaly on OND days of each MJO phase with amplitude >= 1, and on weak days,
    over the composite years (all years with data, 2026 excluded)
  - significance: share of 2000 random draws of the same number of OND days (from all
    composite-year OND days) whose mean anomaly is at least as far from zero; days are
    drawn in blocks of 5 consecutive days so persistence is kept
  - the same means for OND 2026 alone, for comparison with the composites

Regions (land points only; boxes are approximate and documented here):
  kenya         4.7S to 5.0N, 33.9E to 41.9E
  highlands     1.6S to 0.6N, 36.0E to 38.0E   central highlands including Nairobi
  lake_basin    1.2S to 1.2N, 34.0E to 35.6E   western Kenya, Lake Victoria basin
  coast         4.7S to 1.5S, 38.8E to 41.5E

Input:  processed/drivers/rmm_era5.csv (12_mjo_rmm.py), daily rainfall files, climatologies
        for the land mask
Output: processed/drivers/mjo_composites.csv (product, region, phase, n_days, mean anomaly
        mm/day, anomaly as percent of the climatological mean, p value, 2026 values), from
        the intraseasonal anomaly; mjo_composites_full_anomaly.csv, the same from the full
        anomaly
        figures/drivers/mjo_rain_composites.png

Run:  source env.sh && python3 scripts/14_mjo_composites.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from ea_ond2026 import config, regrid

REGIONS = {
    "kenya": (-4.7, 5.0, 33.9, 41.9, "Kenya"),
    "highlands": (-1.6, 0.6, 36.0, 38.0, "Central highlands"),
    "lake_basin": (-1.2, 1.2, 34.0, 35.6, "Lake Victoria basin"),
    "coast": (-4.7, -1.5, 38.8, 41.5, "Coast"),
}
OND = (10, 11, 12)
NDRAW = 2000
BLOCK = 5
WINDOW = 31


# ---------------------------------------------------------------- data

def year_files(folder, pattern):
    out = {}
    for f in sorted(folder.glob(pattern)):
        for tok in f.stem.split("_"):
            if tok.isdigit() and len(tok) == 4:
                out[int(tok)] = f
                break
    return out


def regional_series(files: dict, var, domain, land: xr.DataArray) -> pd.DataFrame:
    """Daily land-only area means per region, one column per region."""
    rows = []
    for y in sorted(files):
        with xr.open_dataset(files[y]) as ds:
            da = ds[var] if var and var in ds else ds[list(ds.data_vars)[0]]
            da = regrid.to_p25(da.load().astype("float32"), domain)
        da = da.where(land.reindex_like(da, method="nearest", tolerance=1e-3))
        w = np.cos(np.deg2rad(da["latitude"]))
        cols = {}
        for k, (s, n, west, east, _) in REGIONS.items():
            sub = da.sel(latitude=slice(s, n), longitude=slice(west, east))
            cols[k] = sub.weighted(w.sel(latitude=sub["latitude"])).mean(["latitude", "longitude"]).to_series()
        rows.append(pd.DataFrame(cols))
    df = pd.concat(rows).sort_index()
    return df[~df.index.duplicated(keep="last")]


def anomalies(df: pd.DataFrame, base: tuple[int, int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Anomaly from the smoothed day-of-year mean of the base years; also returns the clim."""
    d = df[~((df.index.month == 2) & (df.index.day == 29))]
    doy = lambda idx: idx.dayofyear - ((idx.is_leap_year) & (idx.month > 2)).astype(int)  # noqa: E731
    b = d[(d.index.year >= base[0]) & (d.index.year <= base[1])]
    clim = b.groupby(doy(b.index)).mean().sort_index()
    clim = clim.rolling(WINDOW, center=True, min_periods=WINDOW // 2).mean()
    c = clim.reindex(doy(d.index)).set_index(d.index)
    return d - c, c


def block_null(values: np.ndarray, n: int, rng, ndraw=NDRAW, block=BLOCK) -> np.ndarray:
    """Means of n days drawn as random blocks of consecutive days (with replacement)."""
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, len(values) - block + 1, size=(ndraw, nb))
    idx = (starts[..., None] + np.arange(block)).reshape(ndraw, -1)[:, :n]
    return np.nanmean(values[idx], axis=1)


def intraseasonal(anom: pd.DataFrame) -> pd.DataFrame:
    """OND anomalies with each year's own OND mean removed (per column)."""
    a = anom[anom.index.month.isin(OND)]
    return a - a.groupby(a.index.year).transform("mean")


def composites(anom: pd.DataFrame, clim: pd.DataFrame, rmm: pd.DataFrame, rng) -> pd.DataFrame:
    a = anom[anom.index.month.isin(OND)]
    c = clim.loc[a.index]
    j = a.join(rmm[["phase", "amplitude"]], how="inner")
    comp, y26 = j[j.index.year != 2026], j[j.index.year == 2026]
    cats = [(f"P{p}", (comp["phase"] == p) & (comp["amplitude"] >= 1),
             (y26["phase"] == p) & (y26["amplitude"] >= 1)) for p in range(1, 9)]
    cats.append(("weak", comp["amplitude"] < 1, y26["amplitude"] < 1))
    rows = []
    for region in REGIONS:
        pool = comp[region].to_numpy()
        cmean = float(c.loc[comp.index, region].mean())
        for name, sel, sel26 in cats:
            v = comp.loc[sel, region].dropna()
            n = len(v)
            m = float(v.mean()) if n else np.nan
            p = np.nan
            if n >= 5:
                null = block_null(pool, n, rng)
                p = float((np.abs(null) >= abs(m)).mean())
            v26 = y26.loc[sel26, region].dropna()
            rows.append({"region": region, "phase": name, "n_days": n, "anom_mm_day": m,
                         "anom_pct": 100 * m / cmean if cmean else np.nan, "p_value": p,
                         "n_days_2026": len(v26),
                         "anom_2026_mm_day": float(v26.mean()) if len(v26) else np.nan,
                         "years": f"{comp.index.year.min()}-{comp.index.year.max()}"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figure

def figure(table: pd.DataFrame, outfile) -> None:
    prods = list(dict.fromkeys(table["product"]))
    phases = [f"P{p}" for p in range(1, 9)] + ["weak"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True)
    width = 0.8 / len(prods)
    shades = [0.35, 0.6, 0.8, 0.95][: len(prods)]
    for ax, (region, (*_, label)) in zip(axes.flat, REGIONS.items()):
        for i, prod in enumerate(prods):
            t = table[(table["product"] == prod) & (table["region"] == region)].set_index("phase").reindex(phases)
            x = np.arange(len(phases)) + (i - (len(prods) - 1) / 2) * width
            ax.bar(x, t["anom_mm_day"], width, color=str(shades[i]), edgecolor="0.2", lw=0.3,
                   label=prod)
            sig = t["p_value"] < 0.05
            ax.scatter(x[sig.values], t["anom_mm_day"][sig].values + np.sign(t["anom_mm_day"][sig].values) * 0.08,
                       marker="*", s=18, color="k", zorder=3)
            ax.scatter(x, t["anom_2026_mm_day"], marker="o", s=14, color="#2166ac", zorder=4,
                       label="OND 2026" if i == 0 else None)
        ax.axhline(0, color="0.3", lw=0.6)
        ax.set_title(label, fontsize=9)
        ax.set_xticks(np.arange(len(phases)))
        ax.set_xticklabels(["1", "2", "3", "4", "5", "6", "7", "8", "weak"], fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("Rainfall anomaly (mm/day)", fontsize=8)
    for ax in axes[1, :]:
        ax.set_xlabel("MJO phase (amplitude at least 1)", fontsize=8)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("OND daily rainfall anomaly by MJO phase, composite years and 2026", fontsize=11)
    fig.text(0.5, 0.045, "Bars: composite mean (star: p < 0.05, block bootstrap). Dots: OND 2026 mean for the same phase.",
             ha="center", fontsize=7, color="0.3")
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- main

def main() -> None:
    cfg = config.load()
    rmmf = config.path(cfg, "processed", "drivers", "rmm_era5.csv")
    if not rmmf.exists():
        print("No MJO index yet (run 12_mjo_rmm.py).")
        return
    rmm = pd.read_csv(rmmf, index_col=0, parse_dates=True)
    climdir = config.path(cfg, "processed", "climatology")
    land = xr.open_dataset(climdir / "chirps_monthly_stats.nc")["mean"].sel(month=10, drop=True).notnull()
    raw = lambda *p: config.path(cfg, "raw", *p)                       # noqa: E731
    products = {
        "CHIRPS v3": (year_files(raw("chirps"), "chirps3_final_*_ea.nc"), None, (1991, 2020)),
        "TAMSAT v3.1": (year_files(raw("tamsat"), "tamsat31_p25_*_ea.nc"), "precip", (1991, 2020)),
        "ERA5": (year_files(config.path(cfg, "processed", "rainfall"), "era5_tp_daily_*.nc"), "tp_utc", (1991, 2020)),
        "IMERG V07 Late": (year_files(raw("imerg"), "imerg_late_v07_*_ea.nc"), "precip", (2001, 2020)),
    }
    # CHIRPS 2026: final where out, preliminary after
    pre = sorted(raw("chirps").glob("chirps3_prelim_*_2026_ea.nc"))
    rng = np.random.default_rng(2026)
    tables, full = [], []
    for name, (files, var, base) in products.items():
        if len(files) < 10:
            print(f"{name}: {len(files)} years on disk, skipped")
            continue
        df = regional_series(files, var, cfg["domain"], land)
        if name == "CHIRPS v3" and pre:
            p = regional_series({2026: pre[-1]}, None, cfg["domain"], land)
            df = pd.concat([df, p[~p.index.isin(df.index)]]).sort_index()
        anom, clim = anomalies(df, base)
        t = composites(intraseasonal(anom), clim, rmm, rng)
        t.insert(0, "product", name)
        tables.append(t)
        tf = composites(anom, clim, rmm, rng)
        tf.insert(0, "product", name)
        full.append(tf)
        print(f"{name}: {t['years'].iloc[0]}, done")
    if not tables:
        return
    table = pd.concat(tables, ignore_index=True)
    out = config.path(cfg, "processed", "drivers")
    table.to_csv(out / "mjo_composites.csv", index=False, float_format="%.3f")
    fullt = pd.concat(full, ignore_index=True)
    fullt.to_csv(out / "mjo_composites_full_anomaly.csv", index=False, float_format="%.3f")
    k = lambda t: t[(t["region"] == "kenya")].set_index(["product", "phase"])[["anom_mm_day", "p_value"]]  # noqa: E731
    cmp = k(table).join(k(fullt), lsuffix="_intraseasonal", rsuffix="_full").round(3)
    print("Kenya composites, intraseasonal against full anomaly (mm/day, p):")
    print(cmp.to_string())
    figure(table, config.path(cfg, "figures", "drivers", "mjo_rain_composites.png"))
    show = table[table["region"].isin(["kenya", "highlands"])].copy()
    show["anom_mm_day"] = show["anom_mm_day"].round(2)
    show["anom_2026_mm_day"] = show["anom_2026_mm_day"].round(2)
    show["anom_pct"] = show["anom_pct"].round(0)
    print(show[["product", "region", "phase", "n_days", "anom_mm_day", "anom_pct", "p_value",
                "n_days_2026", "anom_2026_mm_day"]].to_string(index=False))
    print("wrote processed/drivers/mjo_composites.csv, mjo_composites_full_anomaly.csv and "
          "figures/drivers/mjo_rain_composites.png")


if __name__ == "__main__":
    main()
