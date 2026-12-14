import importlib.util

import numpy as np
import pandas as pd
import xarray as xr

spec = importlib.util.spec_from_file_location("hv", "scripts/18_hovmoller.py")
hv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hv)


def synthetic(seed=0):
    """An eastward MJO-like wave, plus in 2026 a slow anomaly of convection that moves from
    60E in October to 90E in November (the 'background')."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("1979-01-01", "2026-12-08")
    lon = np.arange(0, 360, 2.5)
    days = np.arange(len(t))
    ang = 2 * np.pi * days / 45.0
    wave = lambda a, s: a * np.cos(np.deg2rad(lon)[None, :] - ang[:, None] + s)   # noqa: E731
    seas = 10 * np.cos(2 * np.pi * t.dayofyear.values / 365.25)[:, None]
    centre = np.where(t.month == 11, 90.0, 60.0)
    bg = -25 * np.exp(-((lon[None, :] - centre[:, None]) / 15.0) ** 2) * ((t.year == 2026) & (t.month >= 10))[:, None]
    mk = lambda a, s, n, extra=0: xr.DataArray(   # noqa: E731
        wave(a, s) + seas + extra + n * rng.standard_normal((len(t), len(lon))),
        dims=("time", "longitude"), coords={"time": t, "longitude": lon})
    return xr.Dataset({"olr": mk(-15.0, 0.0, 8.0, bg) + 230, "u850": mk(2.0, np.pi / 2, 1.5),
                       "u200": mk(-5.0, np.pi / 2, 4.0)}), bg, t, lon


def test_mjo_part_removes_the_wave_and_keeps_the_background(tmp_path):
    ds, bg, t, lon = synthetic()
    fields, last = hv.build(ds, pd.Timestamp("2026-09-01"), pd.Timestamp("2026-12-31"))
    assert last == pd.Timestamp("2026-12-08")
    b = fields["olr_bg_2026"]
    # November: the slow anomaly is centred near 90E, October near 60E
    nov = b.sel(time=slice("2026-11-08", "2026-11-22")).mean("time")
    octo = b.sel(time=slice("2026-10-08", "2026-10-22")).mean("time")
    assert abs(float(nov.idxmin("longitude")) - 90) <= 7.5
    assert abs(float(octo.idxmin("longitude")) - 60) <= 7.5
    # the wave is much weaker after removal than before
    full = fields["olr_2026"].sel(time=slice("2026-09-05", "2026-09-30")).std()
    rest = b.sel(time=slice("2026-09-05", "2026-09-30")).std()
    assert float(rest) < 0.5 * float(full)
    rmm = pd.DataFrame({"amplitude": 1.5, "phase": ((np.arange(len(t)) // 6) % 8 + 1).astype(float)}, index=t)
    hv.figure(fields, rmm, last, tmp_path / "h.png")
    assert (tmp_path / "h.png").stat().st_size > 20000
    s = hv.east_africa_summary(fields)
    assert {"Sep", "Oct", "Nov", "Dec"} <= set(s.index)
