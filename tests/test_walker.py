import importlib.util

import numpy as np
import pandas as pd
import xarray as xr

spec = importlib.util.spec_from_file_location("wk", "scripts/15_walker.py")
wk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wk)


def synthetic(shift_2026=25.0, seed=0):
    """Ascent centred at 100E in normal years; 2026 centred further east by shift_2026."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("1980-01-01", "2026-11-01", freq="MS")
    lon = np.arange(0, 360, 1.0)
    lat = np.arange(-30, 30.1, 1.0)
    lev = np.array([1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100.0])
    centre = 100 + 5 * rng.standard_normal(len(t))
    centre[t.year == 2026] += shift_2026
    prof = np.sin(np.pi * (1000 - lev) / 900)                       # deepest at mid levels
    w_lon = -0.05 * np.exp(-((lon[None, :] - centre[:, None]) / 25) ** 2) + 0.01   # Pa/s
    w_eq = w_lon[:, None, :] * prof[None, :, None]
    u_eq = np.broadcast_to(-3 * np.cos(np.deg2rad(lon))[None, None, :], w_eq.shape).copy()
    glat = np.exp(-(lat / 8) ** 2)
    w500 = w_lon[:, None, :] * glat[None, :, None]
    d200 = -w500 * 2e-4
    u850 = np.zeros_like(w500) - 2.0
    ds = xr.Dataset(
        {"w_eq": (("time", "level", "longitude"), w_eq), "u_eq": (("time", "level", "longitude"), u_eq),
         "w500": (("time", "latitude", "longitude"), w500), "d200": (("time", "latitude", "longitude"), d200),
         "u850": (("time", "latitude", "longitude"), u850), "u200": (("time", "latitude", "longitude"), u850)},
        coords={"time": t, "level": lev, "longitude": lon, "latitude": lat})
    return ds, centre


def test_ascent_centroid_tracks_the_shift():
    ds, centre = synthetic()
    s = wk.season(ds, "ON")
    c = wk.ascent_centroid(s["w500"]).to_series()
    true = pd.Series(centre, index=ds.time.values).groupby(lambda d: d.year).apply(
        lambda x: x[[d.month in (10, 11) for d in x.index]].mean())
    assert np.corrcoef(c.values, true.loc[c.index].values)[0, 1] > 0.9
    assert c.loc[2026] > c.loc[1991:2020].mean() + 15


def test_season_needs_all_months():
    ds, _ = synthetic()
    assert 2026 in wk.season(ds, "ON")["year"].values
    assert 2026 not in wk.season(ds, "OND")["year"].values
    assert 2025 in wk.season(ds, "OND")["year"].values


def test_partial_r_removes_a_shared_driver():
    rng = np.random.default_rng(2)
    z = pd.Series(rng.standard_normal(500))
    x = z + 0.1 * rng.standard_normal(500)
    y = z + 0.1 * rng.standard_normal(500)
    pr, n = wk.partial_r(x, y, z)
    assert abs(pr) < 0.15 and n == 500


def test_main_end_to_end(tmp_path, monkeypatch):
    ds, centre = synthetic()
    monkeypatch.setenv("EA_DATA", str(tmp_path))
    monkeypatch.setenv("EA_WORK", str(tmp_path / "work"))
    out = tmp_path / "processed" / "drivers"
    out.mkdir(parents=True)
    ds.to_netcdf(out / "walker_inputs.nc")
    years = np.arange(1980, 2027)
    rain = pd.DataFrame({k: pd.Series(-(centre[::12][: len(years)] - 100) / 20, index=years)
                         for k in map(str, wk.SEASONS)})
    monkeypatch.setattr(wk, "kenya_rain", lambda cfg, product="ERA5": rain)
    monkeypatch.setattr(wk.config, "path", lambda cfg, key, *p: (tmp_path / key).joinpath(*p))
    monkeypatch.setattr("sys.argv", ["15_walker.py"])
    wk.main()
    text = (out / "walker_summary.txt").read_text()
    assert "October to November:" in text and "December: 2026 not complete" in text
    for f in ("walker_section.png", "walker_maps.png", "walker_index_scatter.png"):
        assert (tmp_path / "figures" / "drivers" / f).stat().st_size > 20000
