import numpy as np
import xarray as xr

from ea_ond2026 import regrid

DOM = {"south": -1.0, "north": 1.0, "west": 35.0, "east": 36.0}


def field(values):
    lat = np.round(np.arange(-0.95, 1.0, 0.1), 2)
    lon = np.round(np.arange(35.05, 36.0, 0.1), 2)
    return xr.DataArray(values(lat, lon), dims=("latitude", "longitude"),
                        coords={"latitude": lat, "longitude": lon}).expand_dims(time=[0])


def test_constant_stays_constant():
    out = regrid.to_p25(field(lambda la, lo: np.full((la.size, lo.size), 3.0)), DOM)
    assert out.shape == (1, 8, 4)
    assert np.allclose(out.values, 3.0)
    assert np.allclose(out.longitude.values, [35.125, 35.375, 35.625, 35.875])


def test_area_weighted_mean_and_total():
    rng = np.random.default_rng(1)
    f = field(lambda la, lo: rng.random((la.size, lo.size)))
    out = regrid.to_p25(f, DOM)
    assert np.isclose(out.mean(), f.mean())                     # area total kept
    # first 0.25 cell: lon 35.00-35.25 -> 0.1 cells 35.05, 35.15 full and half of 35.25
    w = np.array([1, 1, 0.5])
    expect = (f.values[0, :2, :3].mean(axis=0) * w).sum() / w.sum()
    # lat edges -1.00 to -0.75 -> 0.1 cells -0.95, -0.85 full and half of -0.75
    sub = f.values[0, :3, :3]
    expect = (sub * np.outer(w, w)).sum() / np.outer(w, w).sum()
    assert np.isclose(out.values[0, 0, 0], expect)


def test_era5_points_move_to_common_centres():
    lat = np.arange(-1.0, 1.01, 0.25)
    lon = np.arange(35.0, 36.01, 0.25)
    da = xr.DataArray(np.add.outer(lat, lon), dims=("latitude", "longitude"),
                      coords={"latitude": lat, "longitude": lon})
    out = regrid.to_p25(da, DOM)
    assert np.allclose(out.latitude.values[0], -0.875)
    assert np.isclose(float(out.isel(latitude=0, longitude=0)), -0.875 + 35.125)


def test_conservative_keeps_integrals_and_constants():
    import numpy as np
    import xarray as xr
    from ea_ond2026 import regrid

    lat = np.arange(-10, 10.01, 0.25)
    lon = np.arange(0, 360, 0.25)
    rng = np.random.default_rng(0)
    da = xr.DataArray(rng.random((2, lat.size, lon.size)), dims=("time", "latitude", "longitude"),
                      coords={"time": [0, 1], "latitude": lat, "longitude": lon})
    tlat = np.arange(-9.5, 9.51, 0.5)
    tlon = np.arange(-180, 180, 0.625)
    out = regrid.conservative(da, tlat, tlon)
    assert out.dims == ("time", "latitude", "longitude") and np.isfinite(out).all()
    const = regrid.conservative(xr.ones_like(da) * 3.0, tlat, tlon)
    assert np.allclose(const, 3.0)
    lin = xr.DataArray(np.broadcast_to(lon, (lat.size, lon.size)).copy(), dims=("lat", "lon"),
                       coords={"lat": lat, "lon": lon})
    r = regrid.conservative(lin, None, np.arange(10, 300, 0.625))
    assert np.allclose(r.values[0], np.arange(10, 300, 0.625), atol=1e-4)


def test_conservative_integral_and_missing():
    import numpy as np
    import xarray as xr
    from ea_ond2026 import regrid

    lat = np.arange(-11.875, 12, 0.25)        # edges on multiples of 0.25: -12 .. 12
    lon = np.arange(30.125, 50, 0.25)         # edges 30 .. 50
    rng = np.random.default_rng(1)
    da = xr.DataArray(rng.random((lat.size, lon.size)), dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
    tlat = np.arange(-11, 12, 2.0)            # edges -12 .. 12
    tlon = np.arange(31, 50, 2.0)             # edges 30 .. 50
    out = regrid.conservative(da, tlat, tlon)
    a_src = float(da.weighted(np.cos(np.deg2rad(da.lat))).mean())
    w = np.diff(np.sin(np.deg2rad(regrid.cell_edges(tlat))))[:, None] * np.ones(tlon.size)
    a_out = float((out.values * w).sum() / w.sum())
    w_src = np.diff(np.sin(np.deg2rad(regrid.cell_edges(lat))))[:, None] * np.ones(lon.size)
    a_ref = float((da.values * w_src).sum() / w_src.sum())
    assert abs(a_out - a_ref) < 1e-6 and abs(a_src - a_ref) < 1e-3
    # a cell beyond the source domain is missing; a cell mostly missing (land) is missing
    beyond = regrid.conservative(da, np.array([11.0, 13.0]), np.array([31.0, 33.0]))
    assert np.isfinite(beyond.values[0, 0]) and np.isnan(beyond.values[1, 0])
    holes = da.where(~((da.lat > -2) & (da.lat < 2) & (da.lon < 34)))
    h = regrid.conservative(holes, np.array([-1.0, 1.0, 3.0]), np.array([31.0, 33.0]))
    assert np.isnan(h.values[0, 0]) and np.isfinite(h.values[2, 0])
