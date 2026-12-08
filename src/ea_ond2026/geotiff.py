"""Read a single band GeoTIFF into an xarray DataArray (lat, lon).

Uses rasterio when it is installed, otherwise tifffile (pure Python; install with
'pip install --user tifffile' if neither is present). Grid cell centres are built
from the file's geotransform, so any resolution works.
"""

from __future__ import annotations

import numpy as np
import xarray as xr


def _coords(x0, y0, dx, dy, ny, nx):
    lon = x0 + dx * (np.arange(nx) + 0.5)
    lat = y0 + dy * (np.arange(ny) + 0.5)      # dy is negative for north-up files
    return np.round(lat, 6), np.round(lon, 6)


def read(path) -> xr.DataArray:
    try:
        import rasterio
        with rasterio.open(path) as src:
            a = src.read(1).astype("float32")
            t = src.transform
            nodata = src.nodata
        lat, lon = _coords(t.c, t.f, t.a, t.e, *a.shape)
    except ImportError:
        import tifffile
        with tifffile.TiffFile(path) as tf:
            page = tf.pages[0]
            a = page.asarray().astype("float32")
            tags = page.geotiff_tags or {}
            tie = tags.get("ModelTiepoint")
            scale = tags.get("ModelPixelScale")
            nodata = None
            nd = page.tags.get("GDAL_NODATA")
            if nd is not None:
                try:
                    nodata = float(str(nd.value).strip("\x00 "))
                except ValueError:
                    nodata = None
        if tie is None or scale is None:
            raise ValueError(f"{path}: no georeferencing tags")
        lat, lon = _coords(tie[3], tie[4], scale[0], -scale[1], *a.shape)
    if nodata is not None:
        a[a == nodata] = np.nan
    a[a < -9000] = np.nan                          # CHIRPS uses -9999 for missing
    return xr.DataArray(a, dims=("latitude", "longitude"),
                        coords={"latitude": lat, "longitude": lon})
