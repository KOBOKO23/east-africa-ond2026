"""Climatologies and anomalies for daily fields.

All functions take a daily Dataset or DataArray with a 'time' dimension covering
several years, and use only the baseline years (1991 to 2020 by default).

Pentads follow the usual convention: six per month, the sixth runs from day 26 to
the end of the month, so a year has 72.
"""

from __future__ import annotations

import numpy as np
import xarray as xr


def pentad_of(time: xr.DataArray) -> xr.DataArray:
    m = time.dt.month
    d = time.dt.day
    return ((m - 1) * 6 + np.minimum((d - 1) // 5, 5) + 1).rename("pentad")


def baseline(da, start: int = 1991, end: int = 2020):
    return da.sel(time=(da["time"].dt.year >= start) & (da["time"].dt.year <= end))


def monthly(da, how: str = "sum"):
    """Calendar month totals (rain) or means (everything else) per year."""
    r = da.resample(time="1MS")
    out = r.sum(min_count=1) if how == "sum" else r.mean()
    first = da[list(da.data_vars)[0]] if isinstance(da, xr.Dataset) else da
    space = [d for d in first.dims if d != "time"]
    # a month is kept if every day of it is in the record (a day counts when any grid
    # point has a value; sea and lake points without data do not matter) ...
    present = first.notnull().any(space) if space else first.notnull()
    ndays = present.resample(time="1MS").sum()
    days = ndays["time"].dt.days_in_month
    out = out.sel(time=(ndays == days).values)
    # ... and a grid point is masked in a month where it misses any day
    ncell = da.resample(time="1MS").count().sel(time=out["time"])
    return out.where(ncell == out["time"].dt.days_in_month)


def pentads(da, how: str = "sum"):
    """Pentad totals or means per year, indexed by (year, pentad)."""
    p = pentad_of(da["time"])
    key = (da["time"].dt.year * 100 + p).rename("yp")
    g = da.groupby(key)
    out = g.sum() if how == "sum" else g.mean()
    yp = out["yp"].values
    out = out.assign_coords(year=("yp", yp // 100), pentad=("yp", yp % 100))
    return out


def stats_by(da, group: str, start: int = 1991, end: int = 2020):
    """Mean, standard deviation and tercile limits by month or pentad over the baseline.
    da: output of monthly() (group='month') or pentads() (group='pentad')."""
    if group == "month":
        b = baseline(da, start, end)
        g = b.groupby("time.month")
    else:
        b = da.sel(yp=(da["year"] >= start) & (da["year"] <= end))
        g = b.groupby("pentad")
    return xr.Dataset({
        "mean": g.mean(),
        "std": g.std(ddof=1),
        "q33": g.quantile(1 / 3).drop_vars("quantile"),
        "q67": g.quantile(2 / 3).drop_vars("quantile"),
        "nyears": g.count(),
    })


def daily_clim(da, start: int = 1991, end: int = 2020, window: int = 31):
    """Smoothed day of year climatology (mean) for anomalies of circulation fields.
    Feb 29 is dropped so every year has 365 days; smoothing wraps around the year,
    which matters little here because only Aug to Dec is used."""
    b = baseline(da, start, end)
    b = b.sel(time=~((b["time"].dt.month == 2) & (b["time"].dt.day == 29)))
    doy = b["time"].dt.dayofyear - ((b["time"].dt.is_leap_year) & (b["time"].dt.month > 2))
    c = b.groupby(doy.rename("doy")).mean()
    if window > 1:
        c = c.pad(doy=window // 2, mode="wrap").rolling(doy=window, center=True).mean()
        c = c.isel(doy=slice(window // 2, -(window // 2)))
    return c


def daily_anomaly(da, clim):
    t = da["time"]
    doy = t.dt.dayofyear - ((t.dt.is_leap_year) & (t.dt.month > 2))
    doy = doy.where(~((t.dt.month == 2) & (t.dt.day == 29)), 59)
    return da - clim.sel(doy=doy.rename(None)).drop_vars("doy")


def tercile_class(value, q33, q67):
    """-1 below normal, 0 near normal, +1 above normal."""
    return xr.where(value < q33, -1, xr.where(value > q67, 1, 0)).where(value.notnull())
