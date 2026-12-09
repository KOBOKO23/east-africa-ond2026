"""ERA5 GRIB from MARS to daily fields.

Day conventions
- Analysis fields (pressure levels, TCWV, moisture flux, MSLP, SST): mean of
  00, 06, 12 and 18 UTC, labelled by the UTC date.
- Precipitation, two daily totals:
    tp_utc  00 to 24 UTC, labelled by that date (matches CHIRPS, TAMSAT and IMERG days)
    tp_kmd  03 to 03 UTC (06 to 06 EAT), labelled by the day it starts. The KMD daily
            records file the 06 EAT reading under the previous day (the day most of the
            rain fell); this was confirmed from the data: CHIRPS and TAMSAT day D agree
            best with KMD day D (06_station_vs_grid.py lag table, 9 Dec 2026)
  Days with fewer than 24 hourly values are left as NaN.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

KMD_OFFSET = pd.Timedelta(hours=3)   # 06 EAT = 03 UTC


def open_grib(path: Path | str) -> xr.Dataset:
    return xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""})


def files_for_year(folder: Path, group: str, year: int) -> list[Path]:
    """GRIB files of one group that start in the given year.
    Preliminary (expver 5) files come first so final (expver 1) overrides them."""
    files = sorted(folder.glob(f"era5_{group}_{year}*.grib"))
    return sorted(files, key=lambda p: (p.stem.endswith("_e1"), p.name))


def _drop_dup_times(ds: xr.Dataset, dim: str = "time") -> xr.Dataset:
    _, idx = np.unique(ds[dim].values[::-1], return_index=True)
    keep = np.sort(len(ds[dim]) - 1 - idx)          # keep the LAST occurrence
    return ds.isel({dim: keep})


def analysis_daily(files: list[Path]) -> xr.Dataset:
    parts = []
    for f in files:
        ds = open_grib(f)
        ds = ds.drop_vars([v for v in ("number", "step", "valid_time", "surface") if v in ds.coords])
        parts.append(ds)
    ds = _drop_dup_times(xr.concat(parts, dim="time")).sortby("time")
    counts = ds["time"].dt.floor("D").to_series().value_counts()
    full_days = counts[counts == 4].index
    daily = ds.resample(time="1D").mean()
    return daily.sel(time=daily["time"].isin(full_days.values))


def hourly_precip(ds: xr.Dataset) -> xr.DataArray:
    """Hourly precipitation (mm) on a valid_time axis from an ERA5 forecast tp field.

    Works whether the archive holds accumulations from the forecast start (cumulative
    along step) or per hour; the case is detected from the data."""
    tp = ds["tp"]
    if "step" not in tp.dims:
        raise ValueError("expected a 'step' dimension in the forecast precipitation")
    d = tp.diff("step")
    cumulative = bool((d.min() >= -1e-7).item()) and float(d.mean()) > 0
    if cumulative:
        first = tp.isel(step=[0])
        hourly = xr.concat([first, d], dim="step")
    else:
        hourly = tp
    hourly = hourly.clip(min=0) * 1000.0                       # m to mm
    vt = (hourly["time"] + hourly["step"]).values.reshape(-1)
    stacked = hourly.stack(t=("time", "step")).transpose("t", ...)
    stacked = stacked.drop_vars(["t", "time", "step", "valid_time"], errors="ignore")
    out = stacked.assign_coords(t=vt).rename({"t": "valid_time"})
    out = out.sortby("valid_time")
    _, idx = np.unique(out["valid_time"].values, return_index=True)
    out = out.isel(valid_time=idx)
    out.attrs = {"units": "mm", "cumulative_in_source": str(cumulative)}
    return out


def daily_totals(hourly: xr.DataArray) -> xr.Dataset:
    """tp_utc and tp_kmd daily totals from hourly precipitation.
    An hourly value valid at T covers the hour ending at T."""
    vt = pd.DatetimeIndex(hourly["valid_time"].values)
    eps = pd.Timedelta(seconds=1)
    utc_day = (vt - eps).normalize()
    kmd_day = (vt - KMD_OFFSET - eps).normalize()
    out = {}
    for name, labels in (("tp_utc", utc_day), ("tp_kmd", kmd_day)):
        h = hourly.assign_coords(day=("valid_time", labels))
        tot = h.groupby("day").sum("valid_time")
        n = h.groupby("day").count("valid_time").isel({d: 0 for d in h.dims if d != "valid_time"})
        tot = tot.sel(day=n["day"].values[n.values == 24])
        out[name] = tot.rename({"day": "time"})
    ds = xr.Dataset(out)
    for v in ds.data_vars:
        ds[v].attrs["units"] = "mm"
    ds["tp_utc"].attrs["long_name"] = "precipitation 00 to 24 UTC"
    ds["tp_kmd"].attrs["long_name"] = "precipitation 03 to 03 UTC, labelled by start day (KMD record day)"
    return ds


def precip_daily(files: list[Path]) -> xr.Dataset:
    hours = [hourly_precip(open_grib(f)) for f in files]
    h = xr.concat(hours, dim="valid_time").sortby("valid_time")
    _, idx = np.unique(h["valid_time"].values[::-1], return_index=True)
    h = h.isel(valid_time=np.sort(len(h["valid_time"]) - 1 - idx))
    return daily_totals(h)
