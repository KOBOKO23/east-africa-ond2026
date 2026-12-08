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
