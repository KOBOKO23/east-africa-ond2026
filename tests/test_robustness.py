import importlib.util

import numpy as np
import pandas as pd
import xarray as xr

from ea_ond2026 import merra2


def mod(name):
    spec = importlib.util.spec_from_file_location(name.split(".")[0], f"scripts/{name}")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_indices_and_url():
    assert merra2.lat_index(-90) == 0 and merra2.lat_index(0) == 180 and merra2.lat_index(90) == 360
    assert merra2.lon_index(-180) == 0 and merra2.lon_index(0) == 288 and merra2.lon_index(179.375) == 575
    assert merra2.level_index(1000) == 0 and merra2.level_index(500) == 16 and merra2.level_index(100) == 24
    assert merra2.stream(1985) == "100" and merra2.stream(1995) == "200" and merra2.stream(2005) == "300" and merra2.stream(2026) == "400"
    u = merra2.url("asm", 2026, 11, {"U": ((0, 0), (0, 24), (156, 204), (0, 575)), "OMEGA": ((0, 0), (0, 24), (156, 204), (0, 575))},
                   ccid="C1276812866-GES_DISC")
    assert u.startswith("https://opendap.earthdata.nasa.gov/collections/C1276812866-GES_DISC/granules/"
                        "M2IMNPASM.5.12.4%3AMERRA2_400.instM_3d_asm_Np.202611.nc4.dap.nc4?dap4.ce=")
    assert u.endswith("/U[0:0][0:24][156:204][0:575];/OMEGA[0:0][0:24][156:204][0:575];"
                      "/time[0:0];/lev[0:24];/lat[156:204];/lon[0:575]")


def test_divergence_matches_box_inflow():
    mf = mod("19_moisture_flux.py")
    lat = np.arange(-15, 20.01, 0.5)
    lon = np.arange(22, 52.01, 0.625)
    lo, la = np.meshgrid(lon, lat)
    c = 40.0
    qu = xr.DataArray(-c * (lo - 38), dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
    qv = xr.DataArray(-c * la, dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
    conv = -merra2.divergence(qu, qv) * 86400
    net = float(mf.boundary_inflow(qu, qv)["net"])
    box = float(mf.box_mean(conv))
    assert net > 0 and abs(net - box) / box < 0.08


def synthetic_merra(tmp, shift_2026=True, seed=0):
    rng = np.random.default_rng(seed)
    lat = np.arange(-12, 12.01, 0.5)
    lon = np.arange(-180, 180, 0.625)
    lev = np.array(merra2.LEVELS[:25], float)
    lat2 = np.arange(-16, 21.01, 0.5)
    lon2 = np.arange(21, 53.01, 0.625)
    for k in ("asm", "int", "slv"):
        (tmp / k).mkdir(parents=True, exist_ok=True)
    wet = (1994, 1997, 2006, 2015, 2019, 2023)
    dry = (1991, 2002, 2009, 2018)
    for y in range(1985, 2027):
        for m in (10, 11, 12):
            centre = 55 if (y in wet) else 95 if (y in dry or (y == 2026 and m == 11 and shift_2026)) else 75
            l360 = lon % 360
            prof = np.sin(np.pi * (lev - 100) / 900)[:, None, None]
            om = 0.05 * prof * (np.exp(-((l360 - centre) / 15) ** 2)[None, None, :] * -1 + 0.3) + 0.01 * rng.standard_normal((25, lat.size, lon.size))
            uu = 2 * rng.standard_normal((25, lat.size, lon.size))
            vv = 2 * rng.standard_normal((25, lat.size, lon.size))
            ds = xr.Dataset({"U": (("time", "lev", "lat", "lon"), uu[None]), "V": (("time", "lev", "lat", "lon"), vv[None]),
                             "OMEGA": (("time", "lev", "lat", "lon"), om[None])},
                            coords={"time": [pd.Timestamp(y, m, 1)], "lev": lev, "lat": lat, "lon": lon})
            ds.to_netcdf(tmp / "asm" / f"merra2_asm_{y}{m:02d}.nc4")
            lo, la = np.meshgrid(lon2, lat2)
            s = 30 if y in wet else -30 if (y in dry or y == 2026) else 0
            q = xr.Dataset({"UFLXQV": (("time", "lat", "lon"), (-150 - s * (lo - 37) / 5 + 5 * rng.standard_normal(lo.shape))[None]),
                            "VFLXQV": (("time", "lat", "lon"), (-s * la / 5 + 5 * rng.standard_normal(lo.shape))[None])},
                           coords={"time": [pd.Timestamp(y, m, 1)], "lat": lat2, "lon": lon2})
            q.to_netcdf(tmp / "int" / f"merra2_int_{y}{m:02d}.nc4")
            t = xr.Dataset({"TQV": (("time", "lat", "lon"), (40 + rng.standard_normal(lo.shape))[None])},
                           coords={"time": [pd.Timestamp(y, m, 1)], "lat": lat2, "lon": lon2})
            t.to_netcdf(tmp / "slv" / f"merra2_slv_{y}{m:02d}.nc4")


def test_walker_and_moisture_pipeline(tmp_path):
    rb = mod("22_robustness_merra2.py")
    wk = mod("15_walker.py")
    mf = mod("19_moisture_flux.py")
    synthetic_merra(tmp_path)
    m2 = rb.walker_inputs(sorted((tmp_path / "asm").glob("*.nc4")))
    assert set(m2.data_vars) == {"u_eq", "w_eq", "w500", "d200", "u850", "u200"} and "level" in m2.dims
    tab = rb.walker_table(wk, m2)
    nov = tab[tab.month == 11].set_index("year")["ascent_anom_lon"]
    assert nov.reindex(rb.WET).max() < nov.reindex(rb.DRY).min()
    assert nov[2026] > nov.reindex(rb.WET).max()
    era = m2.copy(deep=True)
    era["w_eq"] = era["w_eq"] * 1.1
    wt = {"ERA5": rb.walker_table(wk, era), "MERRA-2": tab}
    mon = rb.moisture_monthly(sorted((tmp_path / "int").glob("*.nc4")), sorted((tmp_path / "slv").glob("*.nc4")))
    b = mf.budget_table(mon, None)
    nov_b = b[b.month == 11].set_index("year")
    assert nov_b.loc[2026, "conv_anom"] < 0 < nov_b.reindex(rb.WET)["conv_anom"].mean()
    text = rb.summary(wt, None, {"ERA5": b, "MERRA-2": b})
    assert "exact rank test p" in text and "Agreement between the reanalyses" in text
    p = rb.exact_rank_p([1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11])
    assert abs(p - 2 / 462) < 1e-9
    rb.figure({"ERA5": era, "MERRA-2": m2}, wt, wk, tmp_path / "f.png")
    assert (tmp_path / "f.png").stat().st_size > 20000
    import shutil; shutil.copy(tmp_path / "f.png", "/tmp/rob.png")


def test_ersst_checks():
    es = mod("21_ersst_indices.py")
    idx = pd.date_range("1980-01-01", "2026-11-01", freq="MS")
    rng = np.random.default_rng(1)
    df = pd.DataFrame({k: rng.normal(0, 0.3, len(idx)) for k in ("nino34", "iod_west", "iod_east", "dmi")}, index=idx)
    df.loc["2026-11-01", "iod_east"] = 2.0
    c = es.november_checks(df)
    assert c["east_rank_2026"] == 1 and c["east_n"] == 11
    t = es.compare_table(df, df + 0.1)
    assert np.allclose(t["r"], 1) and np.allclose(t["mean_diff_K"], 0.1)


def test_common_grid_era5_to_merra2():
    rb = mod("22_robustness_merra2.py")
    mf = mod("19_moisture_flux.py")
    wk = mod("15_walker.py")
    # ERA5-like inputs on 0.25 deg, 0 to 360, names latitude/longitude, a smooth field
    lat = np.arange(-30, 30.01, 0.25)
    lon = np.arange(0, 360, 0.25)
    lev = np.array([1000., 850., 500., 200., 100.])
    t = pd.date_range("1990-10-01", periods=3, freq="MS")
    f2 = lambda la, lo: np.cos(np.deg2rad(la)) * np.sin(np.deg2rad(lo))   # noqa: E731
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    field = np.broadcast_to(f2(LA, LO), (3,) + LA.shape)
    band = np.broadcast_to(np.sin(np.deg2rad(lon)), (3, lev.size, lon.size))
    era5 = xr.Dataset({k: (("time", "latitude", "longitude"), field) for k in ("w500", "d200", "u850", "u200")}
                      | {k: (("time", "level", "longitude"), band) for k in ("u_eq", "w_eq")},
                      coords={"time": t, "latitude": lat, "longitude": lon, "level": lev})
    m2 = xr.Dataset(coords={"lat": np.arange(-12, 12.01, 0.5), "lon": np.arange(-180, 180, 0.625)})
    c = rb.era5_walker_on(era5, m2)
    assert c["w500"].dims == ("time", "lat", "lon") and c["u_eq"].dims == ("time", "level", "lon")
    LA2, LO2 = np.meshgrid(m2.lat, m2.lon, indexing="ij")
    assert np.nanmax(abs(c["w500"].isel(time=0).values - f2(LA2, LO2))) < 2e-3
    assert np.isfinite(c["w500"]).all()
    # the Kenya box on the MERRA-2 grid: centres inside 4.7S to 5.0N, 33.9E to 41.9E
    box = rb.common_box(m2.lat.values, m2.lon.values, mf.KENYA)
    assert box == (-4.5, 5.0, 34.375, 41.875)
    # the same budget code on both datasets gives the same answer for the same field
    lat2 = np.arange(-15, 20.01, 0.5)
    lon2 = np.arange(22.5, 52.01, 0.625)
    LO3, LA3 = np.meshgrid(lon2, lat2)
    years = np.arange(1990, 2027)
    qu = xr.DataArray(np.broadcast_to(-40 * (LO3 - 38), (years.size, 1) + LO3.shape).copy(),
                      dims=("year", "month", "lat", "lon"), coords={"year": years, "month": [11], "lat": lat2, "lon": lon2})
    qv = qu * 0 - 40 * xr.DataArray(LA3, dims=("lat", "lon"), coords={"lat": lat2, "lon": lon2})
    mon = rb.with_fd_convergence(xr.Dataset({"qu": qu, "qv": qv}))
    b = rb.common_budget(mf, mon, box)
    assert {"conv", "in_east", "in_net", "conv_anom"} <= set(b.columns)
    assert abs(b["conv"].iloc[0] - b["in_net"].iloc[0]) / b["conv"].iloc[0] < 0.08
    del wk


def test_ersst_common_grid_and_mask():
    from ea_ond2026 import regrid
    es = mod("21_ersst_indices.py")
    ci = mod("13_climate_indices.py")
    t = pd.date_range("1980-01-01", "2026-11-01", freq="MS")
    rng = np.random.default_rng(3)
    # ERSST-like 2 deg grid, latitude descending as in the NOAA file
    elat = np.arange(88, -88.1, -2.0)
    elon = np.arange(0, 360, 2.0)
    fine_lat = np.arange(-19.75, 20, 0.5)[::-1]   # edges -20 to 20
    fine_lon = np.arange(0.25, 360, 0.5)
    anom = rng.normal(0, 0.5, t.size)
    seas = np.cos(2 * np.pi * t.month.values / 12)
    e5 = xr.DataArray((300 + seas + anom)[:, None, None] * np.ones((1, fine_lat.size, fine_lon.size), "float32"),
                      dims=("time", "latitude", "longitude"), coords={"time": t, "latitude": fine_lat, "longitude": fine_lon})
    e5 = e5.where(~((e5.latitude > -10) & (e5.latitude < -6) & (e5.longitude > 100) & (e5.longitude < 104)))
    ers = xr.DataArray((26.85 + seas + anom + 0.05)[:, None, None] * np.ones((1, elat.size, elon.size)),
                       dims=("time", "lat", "lon"), coords={"time": t, "lat": elat, "lon": elon}).sortby("lat")
    on = regrid.conservative(e5, np.sort(elat), np.sort(elon)).rename({"latitude": "lat", "longitude": "lon"})
    mask = es.common_mask(on, ers)
    assert not bool(mask.sel(lat=-8, lon=102)) and bool(mask.sel(lat=0, lon=60))
    a = ci.build(on.where(mask))
    b = ci.build(ers.where(mask))
    tab = es.compare_table(a, b)
    assert np.allclose(tab.loc[["iod_west", "iod_east"], "r"], 1, atol=1e-4)   # DMI is ~0 for a uniform field
    assert np.allclose(tab.loc[["iod_west", "iod_east", "dmi"], "rms_K"], 0, atol=1e-3)
