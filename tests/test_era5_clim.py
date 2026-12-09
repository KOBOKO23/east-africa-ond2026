import numpy as np
import pandas as pd
import xarray as xr

from ea_ond2026 import clim, era5


def _fc_tp(days=4, rate_mm=1.0, cumulative=True):
    """Synthetic ERA5 forecast tp: runs at 06 and 18 UTC, steps 1 to 12 h,
    constant rain of rate_mm per hour, stored in metres."""
    base = pd.date_range("2026-10-01 06:00", periods=2 * days, freq="12h")
    steps = pd.to_timedelta(np.arange(1, 13), unit="h")
    per_hour = rate_mm / 1000.0
    vals = np.arange(1, 13) * per_hour if cumulative else np.full(12, per_hour)
    data = np.broadcast_to(vals, (len(base), 12))[:, :, None, None].copy()
    return xr.Dataset(
        {"tp": (("time", "step", "latitude", "longitude"), data)},
        coords={"time": base, "step": steps, "latitude": [0.0], "longitude": [37.0]},
    )


def test_hourly_detects_cumulative_and_daily_totals():
    for cum in (True, False):
        h = era5.hourly_precip(_fc_tp(cumulative=cum))
        assert np.allclose(h.values, 1.0)
        d = era5.daily_totals(h)
        # every complete day has 24 hours of 1 mm
        # incomplete days are NaN; every complete day has 24 hours of 1 mm
        assert np.allclose(d["tp_utc"].dropna("time", how="all").values, 24.0)
        assert np.allclose(d["tp_kmd"].dropna("time", how="all").values, 24.0)


def test_kmd_day_labels():
    h = era5.hourly_precip(_fc_tp(days=4))
    d = era5.daily_totals(h)
    # first hour is 07 UTC on 1 Oct, so the first complete KMD day (03 to 03 UTC)
    # is 2 Oct 03 UTC to 3 Oct 03 UTC, labelled by its start day, 2 Oct
    kmd = d["tp_kmd"].dropna("time", how="all")
    utc = d["tp_utc"].dropna("time", how="all")
    assert pd.Timestamp(kmd["time"].values[0]) == pd.Timestamp("2026-10-02")
    # first complete UTC day is 2 Oct
    assert pd.Timestamp(utc["time"].values[0]) == pd.Timestamp("2026-10-02")


def _daily(years=range(1991, 1996)):
    t = pd.date_range(f"{years[0]}-08-01", f"{years[-1]}-12-31", freq="D")
    t = t[t.month >= 8]
    vals = np.ones((len(t), 2, 2))
    return xr.DataArray(vals, dims=("time", "lat", "lon"),
                        coords={"time": t, "lat": [0, 1], "lon": [36, 37]})


def test_pentad_numbering():
    t = xr.DataArray(pd.to_datetime(["2026-01-01", "2026-01-26", "2026-01-31", "2026-10-01", "2026-12-31"]), dims="time")
    t = t.assign_coords(time=t)
    assert list(clim.pentad_of(t["time"]).values) == [1, 6, 6, 55, 72]


def test_monthly_and_stats():
    da = _daily()
    m = clim.monthly(da)
    s = clim.stats_by(m, "month", 1991, 1995)
    assert float(s["mean"].sel(month=10).isel(lat=0, lon=0)) == 31.0
    assert float(s["std"].sel(month=10).isel(lat=0, lon=0)) == 0.0


def test_pentad_stats():
    p = clim.pentads(_daily())
    s = clim.stats_by(p, "pentad", 1991, 1995)
    assert float(s["mean"].sel(pentad=55).isel(lat=0, lon=0)) == 5.0
    assert float(s["mean"].sel(pentad=60).isel(lat=0, lon=0)) == 6.0   # 26 to 31 Oct


def test_daily_anomaly_zero_for_constant_field():
    da = _daily()
    c = clim.daily_clim(da, 1991, 1995, window=5)
    a = clim.daily_anomaly(da.sel(time="1993-10"), c)
    assert np.allclose(a.values, 0.0, equal_nan=True) or np.nanmax(np.abs(a.values)) < 1e-9


def test_monthly_ignores_sea_points_and_masks_gappy_cells():
    import xarray as xr
    t = pd.date_range("2001-10-01", "2001-11-30")
    a = np.ones((len(t), 2, 2))
    a[:, 0, 0] = np.nan            # sea point, never any data
    a[5, 1, 1] = np.nan            # one missing day at one land point in October
    da = xr.DataArray(a, dims=("time", "latitude", "longitude"),
                      coords={"time": t, "latitude": [0, 1], "longitude": [0, 1]})
    m = clim.monthly(da, "sum")
    assert m.sizes["time"] == 2
    assert np.isnan(m.values[0, 0, 0]) and np.isnan(m.values[0, 1, 1])
    assert m.values[0, 0, 1] == 31 and m.values[1, 1, 1] == 30
