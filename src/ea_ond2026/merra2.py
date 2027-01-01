"""MERRA-2 monthly fields from NASA GES DISC, subset on the server with OPeNDAP in the cloud.

MERRA-2 is the reanalysis that Funk et al. (2023) use to cross-check ERA5 for the East
African Walker circulation. It is not in MARS, so it is read from GES DISC:

  collection   file                                     used for
  M2IMNPASM    MERRA2_<s>.instM_3d_asm_Np.<YYYYMM>.nc4   U, V, OMEGA on pressure levels
  M2TMNXINT    MERRA2_<s>.tavgM_2d_int_Nx.<YYYYMM>.nc4   UFLXQV, VFLXQV (moisture flux)
  M2TMNXSLV    MERRA2_<s>.tavgM_2d_slv_Nx.<YYYYMM>.nc4   TQV (column water vapour)

GES DISC moved its OPeNDAP service to the Earthdata Cloud; the old goldsmr4/goldsmr5 Hyrax
addresses now answer HTTP 410. The cloud server is addressed by the collection's CMR
concept id, looked up once from the CMR search API:
  https://opendap.earthdata.nasa.gov/collections/<concept id>/granules/
      <short name>.5.12.4:<file>.dap.nc4?dap4.ce=/VAR[a:b][c:d];/lat[c:d];...

<s> is the production stream: 100 (1980 to 1991), 200 (1992 to 2000), 300 (2001 to 2010),
400 (2011 on). A few months were reprocessed as 401; the download tries 401 when 400 is
not found.

The grid is 0.5 deg in latitude (-90 to 90, 361 points) and 0.625 deg in longitude (-180
to 179.375, 576 points). The pressure levels run from 1000 hPa (index 0) to 0.1 hPa.
An OPeNDAP request names index ranges, so only the needed box comes over the network.

Access needs a NASA Earthdata account in ~/.netrc
  machine urs.earthdata.nasa.gov login <user> password <password>
and the application "NASA GESDISC DATA ARCHIVE" approved in the Earthdata profile.
"""

from __future__ import annotations

import netrc
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import xarray as xr

AUTH_HOST = "urs.earthdata.nasa.gov"
LEVELS = [1000, 975, 950, 925, 900, 875, 850, 825, 800, 775, 750, 725, 700, 650, 600, 550,
          500, 450, 400, 350, 300, 250, 200, 150, 100, 70, 50, 40, 30, 20, 10, 7, 5, 4, 3, 2,
          1, 0.7, 0.5, 0.4, 0.3, 0.1]
COLLECTIONS = {
    "asm": ("M2IMNPASM", "5.12.4", "instM_3d_asm_Np"),
    "int": ("M2TMNXINT", "5.12.4", "tavgM_2d_int_Nx"),
    "slv": ("M2TMNXSLV", "5.12.4", "tavgM_2d_slv_Nx"),
}
OPENDAP = "https://opendap.earthdata.nasa.gov/collections"
CMR = "https://cmr.earthdata.nasa.gov/search/collections.json"
_CONCEPT: dict[str, str] = {}
R_EARTH = 6.371e6


def stream(year: int) -> str:
    return "100" if year <= 1991 else "200" if year <= 2000 else "300" if year <= 2010 else "400"


def lat_index(lat: float) -> int:
    return int(round((lat + 90.0) / 0.5))


def lon_index(lon: float) -> int:
    return int(round((((lon + 180.0) % 360.0)) / 0.625))


def level_index(p: float) -> int:
    return LEVELS.index(p)


def file_name(kind: str, year: int, month: int, strm: str | None = None) -> str:
    return f"MERRA2_{strm or stream(year)}.{COLLECTIONS[kind][2]}.{year}{month:02d}.nc4"


def concept_id(kind: str, sess=None) -> str:
    """CMR concept id of the collection (e.g. C1276812...-GES_DISC), looked up once.

    The search is public and is always made without credentials: CMR rejects the Earthdata
    basic authentication that the download session carries (sess is ignored)."""
    if kind not in _CONCEPT:
        import requests

        short, ver, _ = COLLECTIONS[kind]
        r = requests.get(CMR, params={"short_name": short, "version": ver,
                                                "provider": "GES_DISC"}, timeout=60)
        r.raise_for_status()
        entries = r.json()["feed"]["entry"]
        if not entries:
            raise SystemExit(f"CMR has no GES_DISC collection {short} {ver}")
        _CONCEPT[kind] = entries[0]["id"]
    return _CONCEPT[kind]


def constraint(variables: dict[str, tuple]) -> str:
    """DAP4 constraint: each variable cut to index ranges, plus the coordinate variables
    cut like the first variable, whose dimensions are (time, [lev,] lat, lon)."""
    parts, first = [], None
    for name, ranges in variables.items():
        parts.append("/" + name + "".join(f"[{a}:{b}]" for a, b in ranges))
        first = first or ranges
    dims = ["time", "lev", "lat", "lon"] if len(first) == 4 else ["time", "lat", "lon"]
    for d, (a, b) in zip(dims, first):
        parts.append(f"/{d}[{a}:{b}]")
    return ";".join(parts)


def url(kind: str, year: int, month: int, variables: dict[str, tuple], strm: str | None = None,
        ccid: str | None = None) -> str:
    """Cloud OPeNDAP URL that returns a netCDF4 file with the variables cut to index ranges."""
    from urllib.parse import quote

    short, ver, _ = COLLECTIONS[kind]
    ccid = ccid or concept_id(kind)
    granule = quote(f"{short}.{ver}:{file_name(kind, year, month, strm)}", safe="")
    return (f"{OPENDAP}/{ccid}/granules/{granule}.dap.nc4?dap4.ce="
            + quote(constraint(variables), safe="/:;[]"))


def session():
    """A requests session that keeps the Earthdata login across the GES DISC redirects."""
    import requests

    class EarthdataSession(requests.Session):
        def rebuild_auth(self, prepared, response):
            headers = prepared.headers
            if "Authorization" in headers:
                a = urlparse(response.request.url).hostname
                b = urlparse(prepared.url).hostname
                if a != b and AUTH_HOST not in (a, b):
                    del headers["Authorization"]

    s = EarthdataSession()
    try:
        auth = netrc.netrc().authenticators(AUTH_HOST)
    except (FileNotFoundError, netrc.NetrcParseError):
        auth = None
    if not auth:
        raise SystemExit(f"No {AUTH_HOST} entry in ~/.netrc (see the module docstring).")
    s.auth = (auth[0], auth[2])
    return s


def fetch(sess, kind: str, year: int, month: int, variables: dict, target: Path, timeout=600) -> str:
    """Download one subset to target. Returns 'ok', 'exists' or a short reason."""
    if target.exists() and target.stat().st_size > 0:
        return "exists"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    reasons = []
    strms = [stream(year)] + (["401"] if stream(year) == "400" else [])
    for strm in strms:
        u = url(kind, year, month, variables, strm, concept_id(kind, sess))
        r = sess.get(u, stream=True, timeout=timeout)
        if r.status_code in (400, 404):
            reasons.append(f"{strm}: not found")
            continue
        if r.status_code != 200:
            return f"HTTP {r.status_code} for {u[:120]}"
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        try:
            xr.open_dataset(tmp).close()
        except Exception as exc:                     # an HTML login page, a broken file
            tmp.unlink(missing_ok=True)
            return f"not a netCDF file ({exc.__class__.__name__}); check ~/.netrc and the GES DISC approval"
        tmp.rename(target)
        return "ok"
    return "; ".join(reasons) or "not found"


def divergence(u: xr.DataArray, v: xr.DataArray, periodic: bool = False) -> xr.DataArray:
    """Horizontal divergence on the sphere (1/s for winds, kg/m2/s for fluxes):
    div = 1/(a cos phi) [du/dlambda + d(v cos phi)/dphi], centred differences.
    periodic=True wraps in longitude (a global grid)."""
    lat = u["lat"].values
    lon = u["lon"].values
    phi = np.deg2rad(lat)
    dlam = np.deg2rad(np.diff(lon).mean())
    dphi = np.deg2rad(np.diff(lat).mean())
    ax_lat = u.get_axis_num("lat")
    ax_lon = u.get_axis_num("lon")
    U = u.values
    V = v.values
    if periodic:
        du = (np.roll(U, -1, axis=ax_lon) - np.roll(U, 1, axis=ax_lon)) / (2 * dlam)
    else:
        du = np.gradient(U, dlam, axis=ax_lon)
    shape = [1] * U.ndim
    shape[ax_lat] = len(lat)
    cos = np.cos(phi).reshape(shape)
    dv = np.gradient(V * cos, dphi, axis=ax_lat)
    return u.copy(data=(du + dv) / (R_EARTH * cos))
