"""Station list and extraction of gridded values at station points."""

from __future__ import annotations

import pandas as pd
import xarray as xr

from ea_ond2026.config import REPO

STATION_FILE = REPO / "config" / "stations_kmd.csv"


def load() -> pd.DataFrame:
    return pd.read_csv(STATION_FILE)


def coord_names(ds) -> tuple[str, str]:
    lat = "latitude" if "latitude" in ds.coords else "lat"
    lon = "longitude" if "longitude" in ds.coords else "lon"
    return lat, lon


def at_stations(da: xr.DataArray, st: pd.DataFrame, method: str = "nearest") -> pd.DataFrame:
    """Long table (date, station_code, value) of da at each station.
    method: 'nearest' grid point, or 'linear' interpolation."""
    lat, lon = coord_names(da)
    pts = {
        lat: xr.DataArray(st["lat"].values, dims="station"),
        lon: xr.DataArray(st["lon"].values, dims="station"),
    }
    if method == "nearest":
        sel = da.sel(pts, method="nearest")
    else:
        sel = da.interp(pts)
    sel = sel.assign_coords(station=st["station_code"].values)
    df = sel.to_dataframe(name="value").reset_index()
    return df.rename(columns={"time": "date", "station": "station_code"})[["date", "station_code", "value"]]
