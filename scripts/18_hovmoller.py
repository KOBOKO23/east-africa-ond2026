"""Hovmoller (longitude against time) diagrams of tropical convection and low level wind,
September to December 2026, with and without the MJO, and the wet analogue years.

Question: when, and how, did the Indian Ocean convection move east in 2026, and what did
the MJO do on top of that background?

Input: processed/drivers/mjo_inputs_daily.nc from 12_mjo_rmm.py: daily ERA5 OLR, u850 and
u200 averaged over 15S to 15N (cos latitude weights), 2.5 deg, 1979 to 2026.

Method
- Anomaly: daily value minus the mean annual cycle of 1991 to 2020 (mean and first three
  harmonics, as in mjo.annual_cycle).
- MJO part: the projection of each day's fields on the two RMM EOFs (Wheeler and Hendon
  2004, computed here as in 12_mjo_rmm.py: annual cycle and previous 120 day mean removed,
  each field divided by its standard deviation, base 1979 to 2020). The part of the fields
  that the RMM pair describes is (fields x EOFs) x EOFs, put back in physical units.
  It needs no future data, so it works to the last day, unlike a time filter.
- Background (MJO removed): anomaly minus the MJO part. It keeps the slow, seasonal state
  (ENSO, IOD, the Walker circulation) and also faster waves outside the RMM pair.
- Display smoothing: centred running means, 5 days for the full anomaly and 11 days for
  the background (shorter near the last day, where fewer days exist; marked on the plot).

Panels
  (a) OLR anomaly, 2026                 convection with the MJO (negative = more convection)
  (b) OLR anomaly with the MJO removed, 2026
  (c) u850 anomaly with the MJO removed, 2026  (easterly anomalies over the Indian Ocean go
      with a positive IOD)
  (d) OLR anomaly with the MJO removed, mean of the wet analogue years
  A strip on the right of (a) shows the RMM phase on days with amplitude of at least 1.

Output: figures/drivers/hovmoller_2026.png and processed/drivers/hovmoller_2026.nc

Run:  source env.sh && python3 scripts/18_hovmoller.py [--start 2026-09-01] [--end 2026-12-31]
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import BoundaryNorm, ListedColormap

from ea_ond2026 import config, mjo

BASE = (1991, 2020)            # anomalies, as everywhere in the paper
RMM_BASE = (1979, 2020)        # as in 12_mjo_rmm.py
LON = (20.0, 180.0)
EAST_AFRICA = (35.0, 50.0)
WET = (1994, 1997, 2006, 2015, 2019, 2023)
SMOOTH_FULL = 5
SMOOTH_BG = 11
FIELDS = ("olr", "u850", "u200")
PHASE_COLOURS = ["#8c510a", "#d8b365", "#f6e8c3", "#c7eae5", "#5ab4ac", "#01665e", "#542788", "#998ec3"]


# ---------------------------------------------------------------- computation

def anomaly(da: xr.DataArray, base=BASE) -> xr.DataArray:
    da = da.resample(time="1D").mean()
    return da - mjo.annual_cycle(da, *base)


def mjo_part(ds: xr.Dataset, base=RMM_BASE) -> dict[str, xr.DataArray]:
    """The part of OLR, u850 and u200 carried by the RMM EOF pair, in physical units."""
    _, info = mjo.rmm(ds["olr"], ds["u850"], ds["u200"], *base)
    prep = {k: mjo.prepare(ds[k], *base) for k in FIELDS}
    common = None
    for v in prep.values():
        t = pd.DatetimeIndex(v["time"].values)
        common = t if common is None else common.intersection(t)
    prep = {k: v.sel(time=common).transpose("time", "longitude") for k, v in prep.items()}
    norm = info["norm_factors"]
    X = np.concatenate([prep[k].values / norm[k] for k in FIELDS], axis=1)
    E = np.concatenate([info["eofs"][k] for k in FIELDS], axis=1)          # 2 x (3 nlon), orthonormal rows
    good = np.all(np.isfinite(X), axis=1)
    Xm = np.full_like(X, np.nan)
    Xm[good] = (X[good] @ E.T) @ E
    nlon = prep["olr"].sizes["longitude"]
    out = {}
    for i, k in enumerate(FIELDS):
        out[k] = prep[k].copy(data=Xm[:, i * nlon:(i + 1) * nlon] * norm[k]).rename(f"{k}_mjo")
    return out


def running(da: xr.DataArray, n: int) -> xr.DataArray:
    return da.rolling(time=n, center=True, min_periods=n // 2 + 1).mean()


def sector(da: xr.DataArray, lon=LON) -> xr.DataArray:
    return da.sel(longitude=slice(*lon))


def calendar_mean(da: xr.DataArray, years, start: pd.Timestamp, end: pd.Timestamp) -> xr.DataArray:
    """Mean over years of the same calendar days as start..end, on the 2026 time axis."""
    days = pd.date_range(start, end)
    parts = []
    for y in years:
        dy = days.map(lambda d: d.replace(year=y))
        part = da.reindex(time=dy)
        parts.append(part.assign_coords(time=days))
    return xr.concat(parts, dim="year").mean("year")


# ---------------------------------------------------------------- figure

def panel(ax, da, levels, cmap, title, label_letter, end_valid=None):
    t = pd.DatetimeIndex(da["time"].values)
    norm = BoundaryNorm(levels, cmap.N, extend="both")
    im = ax.pcolormesh(da["longitude"], t, da.transpose("time", "longitude").values,
                       cmap=cmap, norm=norm, shading="nearest")
    for x in EAST_AFRICA:
        ax.axvline(x, color="k", lw=0.7, ls="--")
    for m in (10, 11, 12):
        d = pd.Timestamp(t[0].year, m, 1)
        if t[0] <= d <= t[-1]:
            ax.axhline(d, color="k", lw=0.5, alpha=0.6)
    if end_valid is not None and end_valid < t[-1]:
        ax.axhspan(end_valid, t[-1], color="w", alpha=0.45, lw=0)
    ax.set_ylim(t[-1], t[0])                       # time runs down the page
    ax.yaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    ax.set_xticks([30, 60, 90, 120, 150, 180])
    ax.set_xticklabels(["30E", "60E", "90E", "120E", "150E", "180"], fontsize=7)
    ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=8.5)
    ax.text(-0.02, 1.02, f"({label_letter})", transform=ax.transAxes, fontsize=10,
            fontweight="bold", ha="right", va="bottom")
    return im


def phase_strip(ax, rmm: pd.DataFrame, t: pd.DatetimeIndex):
    r = rmm.reindex(t)
    strong = r["amplitude"] >= 1
    for d, ph in r.loc[strong, "phase"].dropna().items():
        ax.axhspan(d - pd.Timedelta(hours=12), d + pd.Timedelta(hours=12),
                   color=PHASE_COLOURS[int(ph) - 1], lw=0)
    ax.set_ylim(t[-1], t[0])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("MJO\nphase", fontsize=6.5)
    ax.text(0.5, -0.01, "amplitude\nat least 1", transform=ax.transAxes, ha="center", va="top", fontsize=5.5)
    # phase numbers where each run starts
    prev = None
    for d, ph in r["phase"].where(strong).items():
        if np.isfinite(ph) and ph != prev:
            ax.text(0.5, d + pd.Timedelta(days=1.5), str(int(ph)), ha="center", va="center", fontsize=6)
        prev = ph if np.isfinite(ph) else None


def figure(fields: dict, rmm: pd.DataFrame | None, last_obs: pd.Timestamp, outfile) -> None:
    olr_levels = [-50, -40, -30, -20, -10, -5, 5, 10, 20, 30, 40, 50]
    u_cmap = plt.get_cmap("PuOr_r", 13)
    u_levels = [-8, -6, -4, -3, -2, -1, 1, 2, 3, 4, 6, 8]
    # BrBG: brown positive (less convection), green negative (more convection), as Figure 3
    olr_cmap = ListedColormap(plt.get_cmap("BrBG_r")(np.linspace(0, 1, len(olr_levels) + 1)))
    fig = plt.figure(figsize=(10.5, 10.5))
    W, H = 0.39, 0.37
    X0, X1, Y0, Y1 = 0.08, 0.53, 0.14, 0.56
    bg_valid = last_obs - pd.Timedelta(days=SMOOTH_BG // 2)
    full_valid = last_obs - pd.Timedelta(days=SMOOTH_FULL // 2)
    ax = fig.add_axes([X0, Y1, W, H])
    panel(ax, fields["olr_2026"], olr_levels, olr_cmap, "OLR anomaly, 2026", "a", full_valid)
    ax2 = fig.add_axes([X1, Y1, W, H])
    im_o = panel(ax2, fields["olr_bg_2026"], olr_levels, olr_cmap,
                 "OLR anomaly with the MJO removed, 2026", "b", bg_valid)
    ax3 = fig.add_axes([X0, Y0, W, H])
    im_u = panel(ax3, fields["u850_bg_2026"], u_levels, u_cmap,
                 "850 hPa zonal wind anomaly with the MJO removed, 2026", "c", bg_valid)
    ax4 = fig.add_axes([X1, Y0, W, H])
    panel(ax4, fields["olr_bg_wet"], olr_levels, olr_cmap,
          f"OLR anomaly with the MJO removed, wet analogue years ({len(WET)})", "d")
    for a in (ax2, ax4):
        a.set_yticklabels([])
    if rmm is not None:
        sax = fig.add_axes([X1 + W + 0.015, Y1, 0.025, H])
        phase_strip(sax, rmm, pd.DatetimeIndex(fields["olr_2026"]["time"].values))
    cax = fig.add_axes([X1 + 0.04, 0.075, W - 0.08, 0.012])
    cb = fig.colorbar(im_o, cax=cax, orientation="horizontal")
    cb.set_label("OLR anomaly (W/m2), panels (a), (b), (d); negative is enhanced convection", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    cax = fig.add_axes([X0 + 0.04, 0.075, W - 0.08, 0.012])
    cbu = fig.colorbar(im_u, cax=cax, orientation="horizontal")
    cbu.set_label("850 hPa zonal wind anomaly (m/s), panel (c); negative is easterly", fontsize=7.5)
    cbu.ax.tick_params(labelsize=7)
    fig.suptitle("Equatorial (15S to 15N) OLR and 850 hPa zonal wind anomalies from 1991 to 2020, "
                 "ERA5", fontsize=9.5, y=0.995)
    fig.text(0.5, 0.005, f"Running means: {SMOOTH_FULL} days in (a), {SMOOTH_BG} days in (b) to (d); "
             "shaded at the end where the window is incomplete. Dashed lines: 35E and 50E. "
             "MJO removed: the part of the fields carried by the RMM EOF pair.",
             ha="center", fontsize=6.5, color="0.3")
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=300)
    plt.close(fig)
    print(f"wrote {outfile}")


# ---------------------------------------------------------------- main

def build(ds: xr.Dataset, start: pd.Timestamp, end: pd.Timestamp):
    anom = {k: anomaly(ds[k]) for k in ("olr", "u850")}
    part = mjo_part(ds)
    bg = {k: anom[k] - part[k].reindex(time=anom[k]["time"]) for k in ("olr", "u850")}
    last_obs = pd.Timestamp(anom["olr"].dropna("time", how="all")["time"].values[-1])
    end = min(end, last_obs)
    sel = lambda da: sector(da).sel(time=slice(start, end))                 # noqa: E731
    fields = {
        "olr_2026": sel(running(anom["olr"], SMOOTH_FULL)),
        "olr_bg_2026": sel(running(bg["olr"], SMOOTH_BG)),
        "u850_bg_2026": sel(running(bg["u850"], SMOOTH_BG)),
        "olr_bg_wet": calendar_mean(sector(running(bg["olr"], SMOOTH_BG)), WET, start, end),
    }
    return fields, last_obs


def east_africa_summary(fields) -> pd.DataFrame:
    """Monthly means over 35E to 50E: how much convection over East Africa, 2026 and wet years."""
    rows = {}
    for k, da in fields.items():
        s = da.sel(longitude=slice(*EAST_AFRICA)).mean("longitude").to_pandas()
        rows[k] = s.resample("MS").mean()
    df = pd.DataFrame(rows)
    df.index = df.index.strftime("%b")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", default="2026-09-01")
    ap.add_argument("--end", default="2026-12-31")
    args = ap.parse_args()
    cfg = config.load()
    drv = config.path(cfg, "processed", "drivers")
    inp = drv / "mjo_inputs_daily.nc"
    if not inp.exists():
        print("No MJO inputs yet (run 12_mjo_rmm.py).")
        return
    ds = xr.open_dataset(inp).load()
    fields, last_obs = build(ds, pd.Timestamp(args.start), pd.Timestamp(args.end))
    rmmf = drv / "rmm_era5.csv"
    rmm = pd.read_csv(rmmf, index_col=0, parse_dates=True) if rmmf.exists() else None
    xr.Dataset({k: v.rename(k) for k, v in fields.items()}).to_netcdf(drv / "hovmoller_2026.nc")
    figure(fields, rmm, last_obs, config.path(cfg, "figures", "drivers", "hovmoller_2026.png"))
    print(f"last day with data: {last_obs:%Y-%m-%d}")
    print("Monthly means over 35E to 50E (OLR W/m2, u850 m/s):")
    print(east_africa_summary(fields).round(1).to_string())


if __name__ == "__main__":
    main()
