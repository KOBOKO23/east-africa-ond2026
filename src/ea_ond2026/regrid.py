"""Put rainfall grids on the common 0.25 deg grid of the study.

The common grid has cell edges on multiples of 0.25 deg, so its centres are at
x.125, x.375, x.625, x.875 (the CHIRPS p25 and TAMSAT 0.25 deg grids).

IMERG is 0.1 deg with edges on multiples of 0.1. A 0.25 cell edge such as 25.25 falls in
the middle of a 0.1 cell, so each 0.1 cell is first split into four 0.05 cells with the
same value, then 5 x 5 blocks of 0.05 cells are averaged. This is an exact area weighted
(conservative) mean for these aligned grids. A 0.25 cell with any missing 0.05 part is set
missing.

ERA5 has 0.25 deg grid points on multiples of 0.25 (half a cell from the common
centres); it is linearly interpolated to the common centres.
"""

from __future__ import annotations

import numpy as np
import xarray as xr

STEP = 0.25


def centres(lo: float, hi: float, step: float = STEP) -> np.ndarray:
    n = int(round((hi - lo) / step))
    return lo + step * (np.arange(n) + 0.5)


def to_p25(da: xr.DataArray, domain: dict) -> xr.DataArray:
    """Area weighted mean of a 0.1 deg (edges on 0.1) field onto the 0.25 deg grid."""
    lat = "latitude" if "latitude" in da.dims else "lat"
    lon = "longitude" if "longitude" in da.dims else "lon"
    res = float(np.round(np.diff(da[lon].values[:2])[0], 6))
    if abs(res - STEP) < 1e-6:
        offset = float(da[lon].values[0]) % STEP
        if abs(offset - STEP / 2) < 1e-6:
            return da                      # already on the common grid
        # ERA5: 0.25 deg grid points on multiples of 0.25, half a cell from the common
        # centres. Linear interpolation to the centres (each is the mean of 4 points).
        return da.sortby(lat).interp({lat: centres(domain["south"], domain["north"]),
                                      lon: centres(domain["west"], domain["east"])})
    if abs(res - 0.1) > 1e-6:
        raise ValueError(f"to_p25 handles 0.1 deg input, got {res}")
    d = da.sortby(lat).sel({lat: slice(domain["south"], domain["north"]),
                            lon: slice(domain["west"], domain["east"])})
    other = [k for k in d.dims if k not in (lat, lon)]
    d = d.transpose(*other, lat, lon)
    fine = d.values.astype("float32").repeat(2, axis=-2).repeat(2, axis=-1)
    ny, nx = fine.shape[-2:]
    if ny % 5 or nx % 5:
        raise ValueError("domain edges must lie on multiples of 0.25 deg")
    blocks = fine.reshape(fine.shape[:-2] + (ny // 5, 5, nx // 5, 5))
    out = blocks.mean(axis=(-3, -1))           # NaN in any part leaves the cell NaN
    coords = {k: d[k] for k in other}
    coords[lat] = centres(domain["south"], domain["north"])
    coords[lon] = centres(domain["west"], domain["east"])
    return xr.DataArray(out, dims=other + [lat, lon], coords=coords, name=d.name, attrs=d.attrs)
