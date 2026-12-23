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


# ---------------------------------------------------------------- conservative remapping
# Used to compare datasets on the coarser of two grids (ERA5 against MERRA-2 and ERSSTv5):
# every target cell is the area weighted mean of the source cells that overlap it, so a
# field's integral over any union of target cells is kept and nothing is interpolated.

def cell_edges(c: np.ndarray) -> np.ndarray:
    """Edges of cells centred on c (any order, regular or not): midpoints, and half a
    cell beyond each end. Latitude edges are clipped to the poles."""
    c = np.asarray(c, float)
    if c.size < 2:
        raise ValueError("cell_edges needs at least two centres")
    mid = 0.5 * (c[1:] + c[:-1])
    return np.concatenate([[c[0] - (mid[0] - c[0])], mid, [c[-1] + (c[-1] - mid[-1])]])


def _overlap(src: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    """Overlap length of each target interval with each source interval, shape (nt, ns).
    Both edge arrays increasing."""
    lo = np.maximum(tgt[:-1, None], src[None, :-1])
    hi = np.minimum(tgt[1:, None], src[None, 1:])
    return np.clip(hi - lo, 0.0, None)


def _lat_weights(src_c, tgt_c):
    s = np.sin(np.deg2rad(np.clip(cell_edges(src_c), -90, 90)))
    t = np.sin(np.deg2rad(np.clip(cell_edges(tgt_c), -90, 90)))
    return _overlap(s, t), np.diff(t)


def _lon_weights(src_c, tgt_c):
    s, t = cell_edges(src_c), cell_edges(tgt_c)
    w = sum(_overlap(s + k, t) for k in (-360.0, 0.0, 360.0))   # either longitude convention
    return w, np.diff(t)


def conservative(da: xr.DataArray, lat=None, lon=None, min_valid=0.5) -> xr.DataArray:
    """Area weighted (first order conservative) mean of da on target cell centres.

    lat, lon: target centres, increasing; give either or both (a field already averaged
    over latitude, such as an equatorial band, needs only lon). Source and target
    longitudes may use different conventions (0 to 360 or -180 to 180).
    A target cell is missing where the source grid does not cover all of it, or where the
    valid (not missing) source area is below min_valid of the cell, as along coasts for SST.
    The source coordinates are named lat/lon or latitude/longitude; the result keeps the names."""
    la = "latitude" if "latitude" in da.dims else "lat"
    lo = "longitude" if "longitude" in da.dims else "lon"
    d = da
    mats = []
    if lat is not None:
        d = d.sortby(la)
        wy, area_y = _lat_weights(d[la].values, np.asarray(lat, float))
        mats.append((la, wy, area_y, np.asarray(lat, float)))
    if lon is not None:
        d = d.sortby(lo)
        wx, area_x = _lon_weights(d[lo].values, np.asarray(lon, float))
        mats.append((lo, wx, area_x, np.asarray(lon, float)))
    if not mats:
        return da
    dims = [k for k in d.dims if k not in [m[0] for m in mats]] + [m[0] for m in mats]
    d = d.transpose(*dims)
    x = d.values.astype("float64")
    valid = np.isfinite(x).astype("float64")
    x = np.where(valid > 0, x, 0.0)
    cover = np.ones(x.shape[len(dims) - len(mats):])
    full = np.ones(())
    for i, (_, w, area, _) in enumerate(mats):
        ax = x.ndim - len(mats) + i
        x = np.moveaxis(np.tensordot(x, w, axes=([ax], [1])), -1, ax)
        valid = np.moveaxis(np.tensordot(valid, w, axes=([ax], [1])), -1, ax)
        cax = i
        cover = np.moveaxis(np.tensordot(cover, w, axes=([cax], [1])), -1, cax)
        full = np.multiply.outer(full, area)
    covered = cover >= full * (1 - 1e-6)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(covered & (valid >= min_valid * full), x / valid, np.nan)
    coords = {k: d[k] for k in dims[:len(dims) - len(mats)]}
    for name, _, _, c in mats:
        coords[name] = c
    keep = {k: v for k, v in d.coords.items() if k not in coords and not (set(v.dims) & {m[0] for m in mats})}
    res = xr.DataArray(out.astype("float32"), dims=dims, coords=coords, name=da.name, attrs=da.attrs)
    return res.assign_coords(keep)


def conservative_ds(ds: xr.Dataset, lat=None, lon=None, min_valid=0.5) -> xr.Dataset:
    """conservative() for every variable of ds; variables without the remapped dims are kept."""
    out = {}
    for k, v in ds.data_vars.items():
        has = [c for c in ("lat", "latitude") if c in v.dims], [c for c in ("lon", "longitude") if c in v.dims]
        out[k] = conservative(v, lat if has[0] else None, lon if has[1] else None, min_valid) \
            if (has[0] and lat is not None) or (has[1] and lon is not None) else v
    return xr.Dataset(out)
