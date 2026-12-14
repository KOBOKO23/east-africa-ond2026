"""Verification of the ECMWF extended range forecasts of weekly rainfall, autumn 2026.

Question: how far ahead did the ECMWF extended range ensemble see the wet October and the
dry November over Kenya, and was the 2026 skill normal for the season (reforecasts)?

Forecasts and model climate
- ENS extended range (stream eefo, 00 UTC, control + 100 members, to day 46) started on
  the odd days of each month, and the reforecasts for the same start days (stream eefh,
  control + 10 members, the 20 previous years), from 10_ecmwf_extended_requests.py.
- Target periods are calendar weeks, Monday to Sunday, as in the ECMWF products. A start
  date s verifies a target week starting on day T when 0 <= L = T - s <= 39 days, so the
  week lies within the 46 days. The week total is acc(24 (L + 7) h) - acc(24 L h).
- Lead week n holds 7 (n - 1) <= L <= 7 n - 1, so "week 1" is a target week that starts
  0 to 6 days after the run. Week 5 and week 6 are kept in the table.
- Each forecast is compared with the model climate of its own start day and lead (the
  reforecasts), which removes the lead dependent model bias:
    anomaly        ensemble mean - reforecast mean
    tercile probs  share of the 101 members below the lower and above the upper tercile
                   of the 220 reforecast values (11 members x 20 years)

Observations
- CHIRPS v3 (main), ERA5 and TAMSAT v3.1, daily, block means onto the 0.5 deg forecast grid
  (on the common 0.25 deg grid first, then the mean of the 2 x 2 cells around each 0.5 deg
  point). Observed anomalies and terciles use the same 20 years as the reforecasts and the
  same calendar days, so forecast and observation share one climate period.
- ERA5 days are 00 to 00 UTC, as the forecast steps. CHIRPS and TAMSAT days are close to
  the KMD day (03 to 03 UTC); at the weekly scale the 3 h offset is small.

Scores, per region (land mean, cos(latitude) weighted) and lead week
- 2026: observed and forecast anomaly, tercile probabilities, observed category, RPS and
  the RPS of climatology (1/3, 1/3, 1/3). RPSS = 1 - sum RPS / sum RPS_clim over weeks.
- Reforecasts (expected skill): each reforecast year in turn is the forecast, with
  climates from the other 19 years (leave one out). Anomaly correlation of the ensemble
  mean and RPSS, pooled over the start dates whose target weeks fall in each month.

Outputs ($EA_DATA/processed/ext/ and figures/forecast/):
  cache/start_YYYYMMDD.nc       week totals for one start date (rebuilt with --rebuild)
  ext_weekly_2026.csv           one row per region, product, start date and target week
  ext_hindcast_skill.csv        reforecast skill by region, product, target month, lead week
  ext_summary.txt               2026 against reforecast skill, October and November targets
  ext_range_weekly.png          weekly anomalies and forecasts at each lead, P(below normal)
  ext_range_maps.png            observed and forecast anomaly maps for chosen target weeks

Run:  source env.sh && python3 scripts/17_extended_range.py [--rebuild] [--map-weeks 2026-10-12 ...]
      (reading the GRIB takes a few minutes per start date the first time; use a batch job:
       sbatch --wrap "source env.sh && python3 scripts/17_extended_range.py" --time=03:00:00 --mem=16G)
"""

from __future__ import annotations

import argparse
import datetime as dt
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

from ea_ond2026 import config, regrid

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAVE_CARTOPY = True
except ImportError:                       # pragma: no cover
    HAVE_CARTOPY = False

REGIONS = {                               # as in 14_mjo_composites.py
    "kenya": (-4.7, 5.0, 33.9, 41.9, "Kenya"),
    "highlands": (-1.6, 0.6, 36.0, 38.0, "Central highlands"),
    "lake_basin": (-1.2, 1.2, 34.0, 35.6, "Lake Victoria basin"),
    "coast": (-4.7, -1.5, 38.8, 41.5, "Coast"),
}
LAST_STEP = 1104                          # hours, day 46
MAX_L = 39                                # last target week start, days after the run
NWEEK = 6
FIG_LEADS = (1, 2, 3, 4)
MAP_WEEKS = ("2026-10-12", "2026-10-26", "2026-11-09", "2026-11-23")
MAP_EXTENT = (28.0, 52.0, -10.0, 12.0)    # west, east, south, north
LEAD_COLOURS = {1: "#08306b", 2: "#2171b5", 3: "#6baed6", 4: "#c6dbef"}
WATER = "#dfe9f2"
PRODUCT_LABELS = {"chirps": "CHIRPS v3", "era5": "ERA5", "tamsat": "TAMSAT v3.1"}
MAIN = "chirps"


# ---------------------------------------------------------------- scores (pure functions)

def lead_week(L):
    """Lead week (1 to 6) of a target week that starts L days after the run."""
    return np.asarray(L) // 7 + 1


def target_weeks(s: dt.date) -> list[tuple[dt.date, int]]:
    """Monday starts T verified by a run on day s, with L = T - s in 0..MAX_L."""
    first = s + dt.timedelta(days=(7 - s.weekday()) % 7)
    out = []
    T = first
    while (T - s).days <= MAX_L:
        out.append((T, (T - s).days))
        T += dt.timedelta(days=7)
    return out


def week_total(acc: xr.DataArray, L: int) -> xr.DataArray:
    """Rain (mm) in days L+1 .. L+7 of a run from an accumulated field with a 'step' in hours."""
    hours = (acc["step"] / np.timedelta64(1, "h")).round().astype(int)
    acc = acc.assign_coords(step=hours.values)
    return acc.sel(step=24 * (L + 7), drop=True) - acc.sel(step=24 * L, drop=True)


def terciles(values) -> tuple[float, float]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return float(np.quantile(v, 1 / 3)), float(np.quantile(v, 2 / 3))


def probs(members, t1: float, t2: float) -> np.ndarray:
    """(below, normal, above) shares of the members; a tie at a tercile counts half each side."""
    m = np.asarray(members, float)
    m = m[np.isfinite(m)]
    lo = (np.sum(m < t1) + 0.5 * np.sum(m == t1)) / m.size
    hi = (np.sum(m > t2) + 0.5 * np.sum(m == t2)) / m.size
    return np.array([lo, 1 - lo - hi, hi])


def category(x: float, t1: float, t2: float) -> int:
    return 0 if x < t1 else (2 if x > t2 else 1)


def rps(p, cat: int) -> float:
    """Ranked probability score for three ordered categories (0 is perfect, 2 the worst)."""
    o = np.zeros(3)
    o[cat] = 1
    return float(np.sum((np.cumsum(p)[:2] - np.cumsum(o)[:2]) ** 2))


RPS_CLIM = {0: rps([1 / 3] * 3, 0), 1: rps([1 / 3] * 3, 1), 2: rps([1 / 3] * 3, 2)}


def rpss(rps_values, rps_clim_values) -> float:
    a, b = np.nansum(rps_values), np.nansum(rps_clim_values)
    return float(1 - a / b) if b > 0 else np.nan


def loo_hindcast(hc: np.ndarray, obs: np.ndarray) -> dict:
    """Leave-one-out reforecast verification for one region, start date and target week.

    hc: (years, members) week totals of the reforecasts; obs: (years,) observed totals.
    Returns per-year ensemble mean anomaly, observed anomaly, RPS and climatological RPS.
    """
    ny = hc.shape[0]
    ok = np.isfinite(obs) & np.all(np.isfinite(hc), axis=1)
    out = {k: np.full(ny, np.nan) for k in ("fc_anom", "obs_anom", "rps", "rps_clim")}
    for y in np.where(ok)[0]:
        others = ok.copy()
        others[y] = False
        if others.sum() < 10:
            continue
        out["fc_anom"][y] = hc[y].mean() - hc[others].mean()
        out["obs_anom"][y] = obs[y] - obs[others].mean()
        t1, t2 = terciles(hc[others].ravel())
        o1, o2 = terciles(obs[others])
        c = category(obs[y], o1, o2)
        out["rps"][y] = rps(probs(hc[y], t1, t2), c)
        out["rps_clim"][y] = RPS_CLIM[c]
    return out


# ---------------------------------------------------------------- forecast files

def _lat_lon(da):
    lat = "latitude" if "latitude" in da.dims else "lat"
    lon = "longitude" if "longitude" in da.dims else "lon"
    return lat, lon


def read_ext(path) -> xr.DataArray:
    """Accumulated rain (mm) with dims (number, [time,] step, lat, lon); cf is number 0."""
    parts = []
    for kind in ("cf", "pf"):
        ds = xr.open_dataset(path, engine="cfgrib",
                             backend_kwargs={"indexpath": "", "filter_by_keys": {"dataType": kind}})
        da = ds["tp"]
        if "number" not in da.dims:
            da = da.expand_dims(number=[int(da["number"].values)] if "number" in da.coords else [0])
        parts.append(da)
    da = xr.concat(parts, dim="number").sortby("number") * 1000.0
    lat, lon = _lat_lon(da)
    return da.rename({lat: "lat", lon: "lon"}).sortby("lat").astype("float32")


def region_weights(lat, lon, land: xr.DataArray) -> dict[str, xr.DataArray]:
    w = {}
    base = np.cos(np.deg2rad(lat)) * xr.ones_like(lon)
    for k, (s, n, west, east, _) in REGIONS.items():
        inside = (lat >= s) & (lat <= n) & (lon >= west) & (lon <= east)
        wk = (base * inside * land).fillna(0)
        w[k] = wk / wk.sum()
    return w


def region_mean(da: xr.DataArray, w: dict) -> xr.DataArray:
    return xr.concat([(da * w[k]).sum(("lat", "lon")) for k in REGIONS],
                     dim=pd.Index(list(REGIONS), name="region"))


def start_cache(fc_file, hc_file, s: dt.date, land, outfile) -> xr.Dataset:
    """Week totals of one start date: regional members and ensemble mean maps."""
    fc = read_ext(fc_file)
    hc = read_ext(hc_file)
    if "time" not in hc.dims:
        raise ValueError(f"{hc_file}: no reforecast dates found")
    # a file still being written by MARS reads without error but is short: never cache it
    nstep = LAST_STEP // 24 + 1
    if fc.sizes["number"] < 101 or fc.sizes["step"] < nstep:
        raise ValueError(f"forecast incomplete ({fc.sizes['number']} members, {fc.sizes['step']} steps)")
    if hc.sizes["time"] < 20 or hc.sizes["number"] < 11 or hc.sizes["step"] < nstep:
        raise ValueError(f"reforecast incomplete ({hc.sizes['time']} years, {hc.sizes['number']} members)")
    w = region_weights(fc["lat"], fc["lon"], land.interp(lat=fc["lat"], lon=fc["lon"]) > 0.5)
    weeks = target_weeks(s)
    rec = {k: [] for k in ("fc_reg", "hc_reg", "fc_map", "hc_map")}
    for T, L in weeks:
        f = week_total(fc, L).load()
        h = week_total(hc, L).load()
        rec["fc_reg"].append(region_mean(f, w).transpose("region", "number").values)
        rec["hc_reg"].append(region_mean(h, w).transpose("region", "time", "number").values)
        rec["fc_map"].append(f.mean("number").values)
        rec["hc_map"].append(h.mean(("number", "time")).values)
    hdates = pd.DatetimeIndex(hc["time"].values).normalize()
    ds = xr.Dataset(
        {"fc_reg": (("week", "region", "member"), np.array(rec["fc_reg"])),
         "hc_reg": (("week", "region", "year", "hmember"), np.array(rec["hc_reg"])),
         "fc_map": (("week", "lat", "lon"), np.array(rec["fc_map"])),
         "hc_map": (("week", "lat", "lon"), np.array(rec["hc_map"])),
         "L": (("week",), np.array([L for _, L in weeks]))},
        coords={"week": pd.DatetimeIndex([T for T, _ in weeks]), "region": list(REGIONS),
                "year": hdates.year.values, "hdate": (("year",), hdates.values),
                "lat": fc["lat"].values, "lon": fc["lon"].values})
    ds.attrs.update(start=f"{s:%Y-%m-%d}", units="mm per week",
                    members_fc=int(fc.sizes["number"]), members_hc=int(hc.sizes["number"]))
    outfile.parent.mkdir(parents=True, exist_ok=True)
    enc = {v: {"zlib": True, "dtype": "float32"} for v in ("fc_reg", "hc_reg", "fc_map", "hc_map")}
    ds.to_netcdf(outfile, encoding=enc)
    return ds


def load_starts(cfg, rebuild: bool, land) -> dict[dt.date, xr.Dataset]:
    raw = config.path(cfg, "raw", "ecmwf_fc", "ext")
    cache = config.path(cfg, "processed", "ext", "cache")
    out = {}
    for fc_file in sorted(raw.glob("ext_fc_tp_*.grib")):
        stamp = fc_file.stem.split("_")[-1]
        s = dt.datetime.strptime(stamp, "%Y%m%d").date()
        hc_file = raw / f"ext_hc_tp_{stamp}.grib"
        cf = cache / f"start_{stamp}.nc"
        if cf.exists() and not rebuild:
            out[s] = xr.open_dataset(cf).load()
            continue
        if not hc_file.exists():
            print(f"{stamp}: no reforecast file, skipped")
            continue
        try:
            out[s] = start_cache(fc_file, hc_file, s, land, cf)
            print(f"{stamp}: {out[s].sizes['week']} target weeks cached")
        except Exception as exc:                       # incomplete or broken GRIB
            print(f"{stamp}: not read ({exc}); check with 10_ecmwf_extended_requests.py --check")
    return out


# ---------------------------------------------------------------- observations

def year_files(folder, pattern):
    out = {}
    for f in sorted(folder.glob(pattern)):
        for tok in f.stem.split("_"):
            if tok.isdigit() and len(tok) == 4:
                out[int(tok)] = f
                break
    return out


def obs_daily(cfg, name, years, lat, lon) -> xr.DataArray | None:
    """Daily rain (mm) on the 0.5 deg forecast points, for the listed years; None if missing."""
    raw = lambda *p: config.path(cfg, "raw", *p)                       # noqa: E731
    if name == "chirps":
        files = year_files(raw("chirps"), "chirps3_final_*_ea.nc")
        pre = sorted(raw("chirps").glob("chirps3_prelim_*_2026_ea.nc"))
        var = None
    elif name == "tamsat":
        files, pre, var = year_files(raw("tamsat"), "tamsat31_p25_*_ea.nc"), [], "precip"
    else:
        files, pre, var = year_files(config.path(cfg, "processed", "rainfall"), "era5_tp_daily_*.nc"), [], "tp_utc"
    need = [y for y in years if y in files]
    if len(need) < 15:
        print(f"{PRODUCT_LABELS[name]}: {len(need)} of {len(years)} years on disk, skipped")
        return None
    parts = []
    for y in (["pre"] if pre else []) + need:      # final files after preliminary: they win
        f = pre[-1] if y == "pre" else files[y]
        with xr.open_dataset(f) as ds:
            da = ds[var] if var and var in ds else ds[list(ds.data_vars)[0]]
            la, lo = _lat_lon(da)
            da = da.rename({la: "lat", lo: "lon"}).sortby("lat")
            da = regrid.to_p25(da, cfg["domain"])
            da = da.sel(time=da["time.month"].isin([8, 9, 10, 11, 12, 1, 2, 3]))
            parts.append(da.interp(lat=lat, lon=lon).astype("float32").load())
    da = xr.concat(parts, dim="time")
    t = pd.Index(da["time"].values).normalize()
    da = da.assign_coords(time=t)
    keep = pd.Series(np.arange(len(t)), index=t).groupby(level=0).last().sort_index().values
    return da.isel(time=keep)


def window(series: pd.Series, start, ndays=7) -> float:
    """Total over ndays from start; NaN unless every day is present."""
    idx = pd.date_range(pd.Timestamp(start), periods=ndays)
    v = series.reindex(idx)
    return float(v.sum()) if v.notna().all() else np.nan


# ---------------------------------------------------------------- tables

def build_tables(starts, obs_reg) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, hrows = [], []
    for s, ds in sorted(starts.items()):
        hdates = pd.DatetimeIndex(ds["hdate"].values)
        for iw, T in enumerate(pd.DatetimeIndex(ds["week"].values)):
            L = int(ds["L"].values[iw])
            for region in REGIONS:
                fc = ds["fc_reg"].sel(region=region).values[iw]
                hc = ds["hc_reg"].sel(region=region).values[iw]          # (year, member)
                t1, t2 = terciles(hc.ravel())
                p = probs(fc, t1, t2)
                for prod, ser in obs_reg.items():
                    o_hist = np.array([window(ser[region], h + pd.Timedelta(days=L)) for h in hdates])
                    o26 = window(ser[region], T)
                    base = dict(region=region, product=prod, start=pd.Timestamp(s), week=T, L=L,
                                lead_week=int(lead_week(L)), month=T.month)
                    # reforecast skill rows (leave one out)
                    lo = loo_hindcast(hc, o_hist)
                    for k, y in enumerate(ds["year"].values):
                        hrows.append({**base, "year": int(y), **{c: lo[c][k] for c in lo}})
                    ok = np.isfinite(o_hist)
                    if np.isfinite(o26) and ok.sum() >= 15:
                        o1, o2 = terciles(o_hist[ok])
                        c = category(o26, o1, o2)
                        rows.append({**base,
                                     "obs_mm_day": o26 / 7, "obs_clim_mm_day": o_hist[ok].mean() / 7,
                                     "obs_anom_mm_day": (o26 - o_hist[ok].mean()) / 7,
                                     "fc_mm_day": fc.mean() / 7, "fc_clim_mm_day": hc.mean() / 7,
                                     "fc_anom_mm_day": (fc.mean() - hc.mean()) / 7,
                                     "p_below": p[0], "p_normal": p[1], "p_above": p[2],
                                     "obs_cat": c, "rps": rps(p, c), "rps_clim": RPS_CLIM[c]})
    return pd.DataFrame(rows), pd.DataFrame(hrows)


def corr(a, b) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 5 else np.nan


def hindcast_skill(h: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (region, prod, month, lw), g in h.groupby(["region", "product", "month", "lead_week"]):
        out.append(dict(region=region, product=prod, month=month, lead_week=lw,
                        n_pairs=int(g["rps"].notna().sum()), n_starts=g["start"].nunique(),
                        acc=corr(g["fc_anom"].values, g["obs_anom"].values),
                        rpss=rpss(g["rps"], g["rps_clim"])))
    return pd.DataFrame(out)


def skill_2026(t: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (region, prod, month, lw), g in t.groupby(["region", "product", "month", "lead_week"]):
        out.append(dict(region=region, product=prod, month=month, lead_week=lw,
                        n_forecasts=len(g), n_weeks=g["week"].nunique(),
                        obs_anom=g["obs_anom_mm_day"].mean(), fc_anom=g["fc_anom_mm_day"].mean(),
                        sign_hit=float(np.mean(np.sign(g["obs_anom_mm_day"]) == np.sign(g["fc_anom_mm_day"]))),
                        p_below_dry_weeks=g.loc[g["obs_cat"] == 0, "p_below"].mean(),
                        rpss=rpss(g["rps"], g["rps_clim"])))
    return pd.DataFrame(out)


def latest_per_lead(t: pd.DataFrame) -> pd.DataFrame:
    """For each target week and lead week, the most recent start date (smallest L)."""
    return t.sort_values("L").groupby(["region", "product", "week", "lead_week"], as_index=False).first()


def write_summary(t, hs, s26, path) -> None:
    lines = ["ECMWF extended range, weekly rainfall, 2026 against the reforecasts",
             "Anomalies in mm/day; RPSS against climatological terciles; ACC: anomaly correlation",
             "of the reforecast ensemble mean (leave one out, 20 years x start dates).", ""]
    for region in REGIONS:
        for prod in sorted(t["product"].unique()):
            lines.append(f"{REGIONS[region][4]}, {PRODUCT_LABELS[prod]}")
            lines.append("  month lead  weeks  obs_anom  fc_anom  sign_hit  P(below)|dry  RPSS_2026  "
                         "RPSS_hc  ACC_hc")
            for month in (9, 10, 11, 12):
                for lw in range(1, NWEEK + 1):
                    a = s26[(s26.region == region) & (s26["product"] == prod) & (s26.month == month)
                            & (s26.lead_week == lw)]
                    b = hs[(hs.region == region) & (hs["product"] == prod) & (hs.month == month)
                           & (hs.lead_week == lw)]
                    if a.empty:
                        continue
                    a, = a.itertuples()
                    rh = b["rpss"].iloc[0] if len(b) else np.nan
                    ah = b["acc"].iloc[0] if len(b) else np.nan
                    lines.append(f"  {month:5d} {lw:4d} {a.n_weeks:6d} {a.obs_anom:9.2f} {a.fc_anom:8.2f} "
                                 f"{a.sign_hit:9.2f} {a.p_below_dry_weeks:12.2f} {a.rpss:10.2f} "
                                 f"{rh:8.2f} {ah:7.2f}")
            lines.append("")
    path.write_text("\n".join(lines))


# ---------------------------------------------------------------- figures

def letter(ax, i, x=-0.08, y=1.04):
    ax.text(x, y, f"({chr(97 + i)})", transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="bottom", ha="right")


def fig_weekly(t, hs, outfile) -> None:
    """(a to d) weekly anomalies per region with forecasts at lead weeks 1 to 4;
    (e) P(below normal) for Kenya by lead and target week; (f) Kenya RPSS by lead."""
    main = t[t["product"] == MAIN]
    if main.empty:
        return
    lat = latest_per_lead(t)
    fig = plt.figure(figsize=(11, 10.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.05], hspace=0.42, wspace=0.18)
    weeks = pd.DatetimeIndex(sorted(main["week"].unique()))
    mid = lambda w: pd.DatetimeIndex(w) + pd.Timedelta(days=3)          # noqa: E731
    for i, region in enumerate(REGIONS):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        o = main[main.region == region].drop_duplicates("week").set_index("week").sort_index()
        ax.bar(mid(o.index), o["obs_anom_mm_day"], width=5.5,
               color=np.where(o["obs_anom_mm_day"] < 0, "#bf812d", "#35978f"), alpha=0.85, zorder=1)
        for prod, ls in (("era5", "-"), ("tamsat", ":")):
            e = t[(t["product"] == prod) & (t.region == region)].drop_duplicates("week").set_index("week").sort_index()
            if len(e):
                ax.plot(mid(e.index), e["obs_anom_mm_day"], color="k", lw=0.9, ls=ls, zorder=2)
        for lw in FIG_LEADS:
            f = lat[(lat["product"] == MAIN) & (lat.region == region) & (lat.lead_week == lw)]
            f = f.set_index("week").sort_index()
            ax.plot(mid(f.index), f["fc_anom_mm_day"], color=LEAD_COLOURS[lw], marker="o", ms=3.5,
                    lw=1.1, mec="k", mew=0.3, zorder=3)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(REGIONS[region][4], fontsize=9)
        ax.set_ylabel("Weekly rainfall anomaly (mm/day)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_xlim(weeks[0] - pd.Timedelta(days=2), weeks[-1] + pd.Timedelta(days=9))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
        letter(ax, i)
    # (e) P(below normal), Kenya, by lead week and target week
    ax = fig.add_subplot(gs[2, 0])
    k = lat[(lat["product"] == MAIN) & (lat.region == "kenya") & (lat.lead_week <= 5)]
    grid = k.pivot(index="lead_week", columns="week", values="p_below").reindex(columns=weeks)
    cmap = ListedColormap(["#f7f7f7", "#f6e8c3", "#dfc27d", "#bf812d", "#8c510a"])
    norm = BoundaryNorm([0, 0.2, 0.4, 0.5, 0.6, 1.0], cmap.N)
    x = np.arange(len(weeks))
    im = ax.pcolormesh(np.append(x, x[-1] + 1) - 0.5, np.arange(0.5, grid.shape[0] + 1),
                       grid.values, cmap=cmap, norm=norm, edgecolors="w", linewidth=0.5)
    cat = main[main.region == "kenya"].drop_duplicates("week").set_index("week")["obs_cat"].reindex(weeks)
    sym = {0: ("v", "#8c510a"), 1: ("o", "0.5"), 2: ("^", "#01665e")}
    for j, c in enumerate(cat.values):         # observed category in a row of its own
        if np.isfinite(c):
            m, col = sym[int(c)]
            ax.scatter(j, 0, marker=m, color=col, s=26, edgecolor="k", lw=0.3)
    ax.set_ylim(-0.5, grid.shape[0] + 0.5)
    ax.axhline(0.5, color="k", lw=0.6)
    ax.set_yticks(np.arange(0, grid.shape[0] + 1))
    ax.set_yticklabels(["Observed"] + [f"Week {w}" for w in grid.index], fontsize=7)
    step = max(1, len(weeks) // 8)
    ax.set_xticks(x[::step])
    ax.set_xticklabels([w.strftime("%d %b") for w in weeks[::step]], fontsize=7)
    ax.set_xlabel("Target week (Monday)", fontsize=8)
    ax.set_title("Kenya, probability of below normal (CHIRPS terciles)", fontsize=9)
    cb = fig.colorbar(im, ax=ax, orientation="vertical", fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=7)
    letter(ax, 4)
    # (f) RPSS by lead week: reforecasts and 2026, October and November targets
    ax = fig.add_subplot(gs[2, 1])
    lws = np.arange(1, 6)
    for dx, month, col in ((-0.2, 10, "#4393c3"), (0.2, 11, "#b2182b")):
        h = hs[(hs.region == "kenya") & (hs["product"] == MAIN) & (hs.month == month)].set_index("lead_week")
        ax.bar(lws + dx, h["rpss"].reindex(lws), width=0.38, color=col, alpha=0.35, edgecolor=col)
        k26 = main[(main.region == "kenya") & (main.month == month)]
        r26 = [rpss(*k26.loc[k26.lead_week == lw, ["rps", "rps_clim"]].values.T) if (k26.lead_week == lw).any()
               else np.nan for lw in lws]
        ax.scatter(lws + dx, r26, color=col, marker="D", s=24, edgecolor="k", lw=0.4, zorder=3)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(lws)
    ax.set_xticklabels([f"Week {w}" for w in lws], fontsize=7)
    ax.tick_params(labelsize=7)
    ax.set_ylabel("RPSS", fontsize=8)
    ax.set_title("Kenya, ranked probability skill score", fontsize=9)
    ax.legend(handles=[Patch(facecolor="#4393c3", alpha=0.35, edgecolor="#4393c3", label="Reforecasts, October"),
                       Patch(facecolor="#b2182b", alpha=0.35, edgecolor="#b2182b", label="Reforecasts, November"),
                       Line2D([], [], marker="D", ls="", color="#4393c3", mec="k", label="2026, October"),
                       Line2D([], [], marker="D", ls="", color="#b2182b", mec="k", label="2026, November")],
              fontsize=6.5, frameon=False, loc="lower left")
    letter(ax, 5)
    handles = [Patch(color="#35978f", label="Observed, CHIRPS v3 (above normal)"),
               Patch(color="#bf812d", label="Observed, CHIRPS v3 (below normal)"),
               Line2D([], [], color="k", lw=0.9, label="Observed, ERA5"),
               Line2D([], [], color="k", lw=0.9, ls=":", label="Observed, TAMSAT v3.1")]
    handles += [Line2D([], [], color=LEAD_COLOURS[w], marker="o", mec="k", mew=0.3, label=f"Forecast, week {w}")
                for w in FIG_LEADS]
    handles += [Line2D([], [], marker=m, ls="", color=c, label=f"Observed {lab}")
                for (m, c), lab in zip(sym.values(), ("below", "near", "above"))]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("ECMWF extended range weekly rainfall forecasts and observations, "
                 "anomalies from the 20 reforecast years", fontsize=10, y=0.995)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.95, bottom=0.12)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=300)
    plt.close(fig)
    print(f"wrote {outfile}")


def map_axes(fig, spec):
    w, e, s, n = MAP_EXTENT
    if HAVE_CARTOPY:
        ax = fig.add_subplot(spec, projection=ccrs.PlateCarree())
        ax.set_extent([w, e, s, n], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.OCEAN, facecolor=WATER, zorder=2)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.4, zorder=3)
        ax.add_feature(cfeature.BORDERS, linewidth=0.3, zorder=3)
        ax.add_feature(cfeature.LAKES, facecolor=WATER, edgecolor="k", linewidth=0.3, zorder=3)
        return ax, {"transform": ccrs.PlateCarree()}
    ax = fig.add_subplot(spec)
    ax.set_xlim(w, e)
    ax.set_ylim(s, n)
    ax.set_aspect("equal")
    return ax, {}


def fig_maps(starts, obs_grid, map_weeks, outfile) -> None:
    """Rows: target weeks. Columns: observed anomaly, forecast anomaly at lead weeks 1 to 4."""
    if obs_grid is None:
        return
    rows = []
    for T in map_weeks:
        T = pd.Timestamp(T)
        cells = {}
        for s, ds in starts.items():
            wk = pd.DatetimeIndex(ds["week"].values)
            if T not in wk:
                continue
            iw = int(np.where(wk == T)[0][0])
            L = int(ds["L"].values[iw])
            lw = int(lead_week(L))
            if lw in FIG_LEADS and (lw not in cells or L < cells[lw][0]):
                cells[lw] = (L, s, (ds["fc_map"].values[iw] - ds["hc_map"].values[iw]) / 7,
                             pd.DatetimeIndex(ds["hdate"].values) + pd.Timedelta(days=L))
        if not cells:
            continue
        idx = pd.date_range(T, periods=7)
        o26 = obs_grid.reindex(time=idx)
        if o26.isnull().all("time").all():
            continue
        # observed climate: the same calendar week in the reforecast years of any start
        hist_starts = next(iter(cells.values()))[3]
        hist = [obs_grid.reindex(time=pd.date_range(h, periods=7)).sum("time", min_count=7) for h in hist_starts]
        clim = xr.concat(hist, "y").mean("y")
        rows.append((T, (o26.sum("time", min_count=7) - clim) / 7, cells))
    if not rows:
        print("maps: no target weeks with observations and forecasts")
        return
    ncol = 1 + len(FIG_LEADS)
    fig = plt.figure(figsize=(2.15 * ncol, 2.25 * len(rows) + 0.9))
    gs = fig.add_gridspec(len(rows), ncol, hspace=0.18, wspace=0.05)
    levels = [-6, -4, -2, -1, -0.5, 0.5, 1, 2, 4, 6]
    cmap = plt.get_cmap("BrBG", len(levels) + 1)
    norm = BoundaryNorm(levels, cmap.N, extend="both")
    k = 0
    for r, (T, obs, cells) in enumerate(rows):
        fields = [("Observed, CHIRPS v3", obs)] + [
            (f"Week {lw}, run {cells[lw][1]:%d %b}" if lw in cells else f"Week {lw}",
             xr.DataArray(cells[lw][2], coords=obs.coords) if lw in cells else None) for lw in FIG_LEADS]
        for c, (title, da) in enumerate(fields):
            ax, tr = map_axes(fig, gs[r, c])
            if da is not None:
                im = ax.pcolormesh(da["lon"], da["lat"], da.values, cmap=cmap, norm=norm,
                                   shading="nearest", zorder=1, **tr)
            ax.set_title(title, fontsize=7, pad=2)
            if c == 0:
                end = T + pd.Timedelta(days=6)
                ax.text(-0.08, 0.5, f"{T:%d %b} to {end:%d %b}", transform=ax.transAxes, rotation=90,
                        va="center", ha="right", fontsize=8)
            ax.text(0.02, 0.98, f"({chr(97 + k)})", transform=ax.transAxes, fontsize=8,
                    fontweight="bold", va="top", ha="left", zorder=5)
            k += 1
    cax = fig.add_axes([0.3, 0.05, 0.4, 0.015])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Weekly rainfall anomaly (mm/day): observed from 20 years of CHIRPS, "
                 "forecast ensemble mean from the reforecasts", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle("Observed and ECMWF extended range forecast weekly rainfall anomalies "
                 "at lead weeks 1 to 4", fontsize=9, y=0.995)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.95, bottom=0.1)
    fig.savefig(outfile, dpi=300)
    plt.close(fig)
    print(f"wrote {outfile}")


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rebuild", action="store_true", help="read the GRIB again for every start date")
    ap.add_argument("--map-weeks", nargs="*", default=list(MAP_WEEKS), help="Mondays of the map rows")
    args = ap.parse_args()
    cfg = config.load()
    climdir = config.path(cfg, "processed", "climatology")
    land = xr.open_dataset(climdir / "chirps_monthly_stats.nc")["mean"].sel(month=10, drop=True).notnull()
    la, lo = _lat_lon(land)
    land = land.rename({la: "lat", lo: "lon"}).astype(float)

    starts = load_starts(cfg, args.rebuild, land)
    if not starts:
        print("No extended range files read.")
        return
    any_ds = next(iter(starts.values()))
    lat, lon = any_ds["lat"], any_ds["lon"]
    years = sorted({int(y) for ds in starts.values() for y in ds["year"].values} | {2026})
    years = sorted(set(years) | {y + 1 for y in years if y < 2026})   # targets run into the next year
    w = region_weights(lat, lon, land.interp(lat=lat, lon=lon) > 0.5)

    obs_reg, obs_grid = {}, None
    for prod in ("chirps", "era5", "tamsat"):
        da = obs_daily(cfg, prod, years, lat, lon)
        if da is None:
            continue
        obs_reg[prod] = region_mean(da.fillna(0) * (da.notnull()), w).to_pandas().T
        # region mean is NaN for a day with no data anywhere in the region
        valid = region_mean(da.notnull().astype(float), w).to_pandas().T
        obs_reg[prod] = obs_reg[prod].where(valid > 0.9)
        if prod == MAIN:
            obs_grid = da
    if not obs_reg:
        print("No observations read.")
        return

    t, h = build_tables(starts, obs_reg)
    out = config.path(cfg, "processed", "ext")
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "ext_weekly_2026.csv", index=False, float_format="%.3f")
    hs = hindcast_skill(h)
    hs.to_csv(out / "ext_hindcast_skill.csv", index=False, float_format="%.3f")
    s26 = skill_2026(t)
    write_summary(t, hs, s26, out / "ext_summary.txt")
    print(f"wrote {out}/ext_weekly_2026.csv, ext_hindcast_skill.csv, ext_summary.txt "
          f"({len(starts)} start dates, {t['week'].nunique()} target weeks)")
    figs = config.path(cfg, "figures", "forecast")
    fig_weekly(t, hs, figs / "ext_range_weekly.png")
    fig_maps(starts, obs_grid, args.map_weeks, figs / "ext_range_maps.png")
    print((out / "ext_summary.txt").read_text())


if __name__ == "__main__":
    main()
