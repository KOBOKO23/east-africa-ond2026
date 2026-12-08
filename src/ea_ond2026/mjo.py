"""Real-time Multivariate MJO index (RMM) after Wheeler and Hendon (2004), from ERA5.

Inputs, daily, averaged over 15S to 15N on a 2.5 deg longitude grid:
  OLR    outgoing longwave radiation at the top of the atmosphere, W m-2
         (from ERA5 top net thermal radiation, ttr: OLR = -ttr / seconds)
  u850   zonal wind at 850 hPa, m s-1
  u200   zonal wind at 200 hPa, m s-1

Steps, as in Wheeler and Hendon (2004):
  1. anomalies from the mean and first three harmonics of the annual cycle (base period)
  2. remove the mean of the previous 120 days (interannual and ENSO variability)
  3. normalise each field by its standard deviation over all longitudes (base period)
  4. combined EOFs of the three fields; RMM1 and RMM2 are the first two principal
     components divided by their base period standard deviation
  5. phase from the angle of (RMM1, RMM2), amplitude = sqrt(RMM1^2 + RMM2^2)

The two leading EOFs of a propagating signal are fixed only up to a rotation (and sign)
of the pair. The pair is therefore aligned to the published BoM RMM by the orthogonal
rotation that fits it best over the overlap (Procrustes); the rotation angle and the
correlations with BoM RMM1 and RMM2 are reported as the check of the recomputed index.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HARMONICS = 3
RUNNING_DAYS = 120


def lat_mean(da: xr.DataArray) -> xr.DataArray:
    lat = "latitude" if "latitude" in da.dims else "lat"
    w = np.cos(np.deg2rad(da[lat]))
    return da.weighted(w).mean(lat)


def olr_daily(files: list[Path], year: int, prev_files: list[Path] | None = None) -> xr.DataArray:
    """Daily mean OLR (W m-2, UTC days) of one year from ERA5 ttr forecasts
    (06 and 18 UTC, steps 1 to 12).

    files: the year's GRIB files (a year may be split into final and preliminary parts;
    later files in the list win where forecasts repeat). The 18 UTC forecast of 31 Dec
    covers the first hours of 1 Jan, so prev_files (the year before) are read for that day.
    Days with fewer than 24 hourly values are dropped."""
    from ea_ond2026.era5 import open_grib

    parts = []
    for f in prev_files or []:
        x = open_grib(f)["ttr"]
        x = x.sel(time=(x["time"].dt.month == 12) & (x["time"].dt.day == 31))
        if x.sizes["time"]:
            parts.append(x)
    parts += [open_grib(f)["ttr"] for f in files]
    ttr = xr.concat(parts, dim="time").load()
    _, idx = np.unique(ttr["time"].values[::-1], return_index=True)
    ttr = ttr.isel(time=np.sort(len(ttr["time"]) - 1 - idx)).sortby("time")
    last, first = float(abs(ttr.isel(step=-1)).mean()), float(abs(ttr.isel(step=0)).mean())
    cumulative = last > 3 * first
    hourly = xr.concat([ttr.isel(step=[0]), ttr.diff("step")], dim="step") if cumulative else ttr
    vt = (hourly["time"] + hourly["step"]).values.reshape(-1)
    st = hourly.stack(t=("time", "step")).transpose("t", ...)
    st = st.drop_vars(["t", "time", "step", "valid_time"], errors="ignore").assign_coords(t=vt)
    st = st.sortby("t")
    _, idx = np.unique(st["t"].values, return_index=True)
    st = st.isel(t=idx)
    day = (pd.DatetimeIndex(st["t"].values) - pd.Timedelta(seconds=1)).normalize()
    st = st.assign_coords(day=("t", day))
    tot = st.groupby("day").sum("t")
    n = st.isel({k: 0 for k in st.dims if k != "t"}).groupby("day").count("t")
    tot = tot.sel(day=n["day"].values[n.values == 24])
    tot = tot.sel(day=pd.DatetimeIndex(tot["day"].values).year == year)
    olr = (-tot / 86400.0).rename({"day": "time"}).rename("olr")
    olr.attrs = {"units": "W m-2", "long_name": "outgoing longwave radiation, daily mean",
                 "ttr_cumulative_in_source": str(cumulative)}
    return olr


def annual_cycle(da: xr.DataArray, start: int, end: int) -> xr.DataArray:
    """Mean plus first HARMONICS harmonics of the annual cycle, fitted over the base years,
    evaluated on every day of da."""
    t = pd.DatetimeIndex(da["time"].values)
    base = (t.year >= start) & (t.year <= end)
    doy = 2 * np.pi * (t.dayofyear.values - 1) / 365.25
    cols = [np.ones_like(doy)]
    for k in range(1, HARMONICS + 1):
        cols += [np.cos(k * doy), np.sin(k * doy)]
    X = np.stack(cols, axis=1)
    y = da.transpose("time", ...).values
    flat = y.reshape(len(t), -1)
    ok = base & np.all(np.isfinite(flat), axis=1)
    coef, *_ = np.linalg.lstsq(X[ok], flat[ok], rcond=None)
    fit = (X @ coef).reshape(y.shape)
    return da.transpose("time", ...).copy(data=fit)


def prepare(da: xr.DataArray, start: int, end: int) -> xr.DataArray:
    """Steps 1 and 2: annual cycle and previous 120 day mean removed (daily, continuous time)."""
    da = da.resample(time="1D").mean()                 # make the daily axis continuous
    anom = da - annual_cycle(da, start, end)
    prev = anom.rolling(time=RUNNING_DAYS, min_periods=RUNNING_DAYS - 10).mean().shift(time=1)
    return anom - prev


def rmm(olr: xr.DataArray, u850: xr.DataArray, u200: xr.DataArray,
        start: int = 1979, end: int = 2020, reference: pd.DataFrame | None = None):
    """RMM1, RMM2, phase and amplitude. Returns (DataFrame, info dict).

    olr, u850, u200: (time, longitude), already averaged over 15S to 15N.
    reference: optional published RMM (columns rmm1, rmm2, date index) used to fix
    the order and sign of the two EOFs."""
    fields = {"olr": olr, "u850": u850, "u200": u200}
    prep = {k: prepare(v, start, end) for k, v in fields.items()}
    common = None
    for v in prep.values():
        t = pd.DatetimeIndex(v["time"].values)
        common = t if common is None else common.intersection(t)
    prep = {k: v.sel(time=common).transpose("time", "longitude") for k, v in prep.items()}
    t = pd.DatetimeIndex(common)
    base = (t.year >= start) & (t.year <= end)

    norm = {}
    blocks = []
    for k, v in prep.items():
        x = v.values
        norm[k] = float(np.nanstd(x[base]))
        blocks.append(x / norm[k])
    X = np.concatenate(blocks, axis=1)                  # time x (3 * nlon)
    good = np.all(np.isfinite(X), axis=1)
    fit = good & base
    Xb = X[fit]
    _, s, vt = np.linalg.svd(Xb - 0, full_matrices=False)
    eofs = vt[:2]                                       # 2 x (3 * nlon)
    var_frac = (s[:2] ** 2) / np.sum(s ** 2)
    pcs = np.full((len(t), 2), np.nan)
    pcs[good] = X[good] @ eofs.T
    sd = np.nanstd(pcs[fit], axis=0)
    pcs = pcs / sd

    info = {"norm_factors": norm, "variance_explained": var_frac.tolist(), "base": (start, end)}
    R = np.eye(2)
    if reference is not None and len(reference):
        ref = reference.reindex(t)
        ok = good & ref[["rmm1", "rmm2"]].notna().all(axis=1).values
        if ok.sum() > 365:
            # orthogonal Procrustes: the rotation (and reflection if needed) of the PC pair
            # that best matches the published index over the overlap
            P, Q = pcs[ok], ref[["rmm1", "rmm2"]].values[ok]
            U, _, Vt = np.linalg.svd(P.T @ Q)
            R = U @ Vt
            pcs = pcs @ R
            info["corr_rmm1"] = float(np.corrcoef(pcs[ok, 0], ref["rmm1"].values[ok])[0, 1])
            info["corr_rmm2"] = float(np.corrcoef(pcs[ok, 1], ref["rmm2"].values[ok])[0, 1])
            info["overlap_days"] = int(ok.sum())
            info["rotation_deg"] = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
            info["reflection"] = bool(np.linalg.det(R) < 0)
    eofs = R.T @ eofs
    nlon = olr.sizes["longitude"]
    info["eofs"] = {k: eofs[:, i * nlon:(i + 1) * nlon] for i, k in enumerate(fields)}
    info["longitude"] = olr["longitude"].values

    df = pd.DataFrame({"rmm1": pcs[:, 0], "rmm2": pcs[:, 1]}, index=t)
    df.index.name = "date"
    df["amplitude"] = np.hypot(df["rmm1"], df["rmm2"])
    df["phase"] = phase_of(df["rmm1"].values, df["rmm2"].values)
    if reference is not None and "overlap_days" in info:
        ref = reference.reindex(t)
        ok = df["phase"].notna() & ref["phase"].notna() & (ref["amplitude"] >= 1) & (df["amplitude"] >= 1)
        info["phase_agreement_strong_days"] = float((df.loc[ok, "phase"] == ref.loc[ok, "phase"]).mean())
    return df, info


def phase_of(r1, r2) -> np.ndarray:
    """MJO phase 1 to 8 from the angle of (RMM1, RMM2); phase 1 starts at 180 deg (-RMM1 axis)
    and phases advance anticlockwise in 45 deg steps (Wheeler and Hendon 2004)."""
    ang = np.degrees(np.arctan2(r2, r1))               # -180 to 180
    ph = np.floor((ang + 180.0) / 45.0).astype("float") + 1
    ph[ph > 8] = 8
    ph[~np.isfinite(ang)] = np.nan
    return ph


def read_bom(path: Path | str) -> pd.DataFrame:
    """BoM rmm.74toRealtime.txt: year month day RMM1 RMM2 phase amplitude [source]."""
    rows = []
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if len(p) < 7 or not p[0].isdigit():
            continue
        try:
            y, m, d = int(p[0]), int(p[1]), int(p[2])
            r1, r2, ph, amp = float(p[3]), float(p[4]), float(p[5]), float(p[6])
        except ValueError:
            continue
        if abs(r1) > 900 or abs(r2) > 900:
            continue
        rows.append((pd.Timestamp(y, m, d), r1, r2, ph, amp))
    df = pd.DataFrame(rows, columns=["date", "rmm1", "rmm2", "phase", "amplitude"]).set_index("date")
    return df
