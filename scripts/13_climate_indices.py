"""Monthly SST indices from ERA5, checked against the published NOAA series.

Indices (area weighted by cos(latitude), sea points only), anomalies from the 1991 to
2020 monthly climatology:
  nino34     5S to 5N, 170W to 120W
  iod_west   10S to 10N, 50E to 70E   (Saji et al. 1999, west pole)
  iod_east   10S to 0, 90E to 110E     (east pole)
  dmi        iod_west minus iod_east
Each also as a 3 month running mean (columns ending _3m, centred), the form used for
ENSO and IOD phase definitions.

Input:  $EA_DATA/raw/era5/sstm/*.grib    (02_era5_requests.py, group sstm)
        $EA_DATA/raw/indices/nino34_*.txt, dmi_*.txt   (11_get_indices.py), for the check
Output: $EA_DATA/processed/drivers/indices_era5.csv
        $EA_DATA/processed/drivers/indices_check.txt   (correlation and RMS difference
        with NOAA CPC ERSSTv5 Nino3.4 and NOAA PSL HadISST DMI over the common months)

Run:  source env.sh && python3 scripts/13_climate_indices.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from ea_ond2026 import config

BOXES = {  # (south, north, west, east), longitudes in degrees east (-180 to 180)
    "nino34": (-5, 5, -170, -120),
    "iod_west": (-10, 10, 50, 70),
    "iod_east": (-10, 0, 90, 110),
}
BASE = (1991, 2020)


def box_mean(sst: xr.DataArray, s, n, w, e) -> pd.Series:
    lat = "latitude" if "latitude" in sst.dims else "lat"
    lon = "longitude" if "longitude" in sst.dims else "lon"
    x = sst.assign_coords({lon: ((sst[lon] + 180) % 360) - 180}).sortby(lon).sortby(lat)
    x = x.sel({lat: slice(s, n), lon: slice(w, e)})
    wts = np.cos(np.deg2rad(x[lat])) * xr.ones_like(x.isel(time=0))
    wts = wts.where(x.isel(time=0).notnull())
    m = (x * wts).sum([lat, lon]) / wts.sum([lat, lon])
    return m.to_series()


def anomalies(raw: pd.DataFrame, base=BASE) -> pd.DataFrame:
    """Anomaly from the monthly mean of the base years, per column."""
    b = raw[(raw.index.year >= base[0]) & (raw.index.year <= base[1])]
    clim = b.groupby(b.index.month).mean()
    return raw - clim.reindex(raw.index.month).set_index(raw.index)


def build(sst: xr.DataArray) -> pd.DataFrame:
    raw = pd.DataFrame({k: box_mean(sst, *v) for k, v in BOXES.items()})
    raw.index = pd.DatetimeIndex(raw.index).to_period("M").to_timestamp()
    an = anomalies(raw)
    an["dmi"] = an["iod_west"] - an["iod_east"]
    for c in list(an.columns):
        an[f"{c}_3m"] = an[c].rolling(3, center=True).mean()
    for k in BOXES:
        an[f"{k}_sst"] = raw[k]
    an.index.name = "month"
    return an


def read_cpc_nino34(path) -> pd.Series:
    """CPC ersst5.nino.mth.91-20.ascii: YR MON NINO1+2 ANOM NINO3 ANOM NINO4 ANOM NINO3.4 ANOM."""
    rows = []
    for line in open(path):
        p = line.split()
        if len(p) >= 10 and p[0].isdigit():
            rows.append((pd.Timestamp(int(p[0]), int(p[1]), 1), float(p[9])))
    return pd.Series(dict(rows), name="nino34_cpc")


def read_psl_table(path, name) -> pd.Series:
    """PSL year-by-12-months table; values below -99 are missing."""
    out = {}
    for line in open(path):
        p = line.split()
        if len(p) == 13 and p[0].isdigit() and len(p[0]) == 4:
            for m, v in enumerate(p[1:], 1):
                v = float(v)
                if v > -99:
                    out[pd.Timestamp(int(p[0]), m, 1)] = v
    return pd.Series(out, name=name)


def compare(a: pd.Series, b: pd.Series) -> str:
    j = pd.concat([a, b], axis=1).dropna()
    if len(j) < 24:
        return f"{a.name} vs {b.name}: only {len(j)} common months"
    r = j.iloc[:, 0].corr(j.iloc[:, 1])
    rms = float(np.sqrt(((j.iloc[:, 0] - j.iloc[:, 1]) ** 2).mean()))
    return (f"{a.name} vs {b.name}: r = {r:.3f}, RMS difference {rms:.2f} K, "
            f"{len(j)} months {j.index[0]:%Y-%m} to {j.index[-1]:%Y-%m}")


def main() -> None:
    from ea_ond2026.era5 import open_grib

    cfg = config.load()
    files = sorted(config.path(cfg, "raw", "era5", "sstm").glob("*.grib"))
    if not files:
        print("No ERA5 monthly SST yet (02_era5_requests.py --groups sstm).")
        return
    parts = []
    for f in files:
        ds = open_grib(f)
        parts.append(ds["sst"].load())
    sst = xr.concat(parts, dim="time").sortby("time")
    _, idx = np.unique(sst["time"].values, return_index=True)
    sst = sst.isel(time=idx)
    df = build(sst)
    out = config.path(cfg, "processed", "drivers")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "indices_era5.csv", float_format="%.3f")

    lines = [f"ERA5 SST indices, anomalies from {BASE[0]} to {BASE[1]}, "
             f"{df.index[0]:%Y-%m} to {df.index[-1]:%Y-%m}"]
    ind = config.path(cfg, "raw", "indices")
    cpc = sorted(ind.glob("nino34_*.txt"))
    dmi = sorted(ind.glob("dmi_*.txt"))
    if cpc:
        lines.append(compare(df["nino34"].rename("nino34_era5"), read_cpc_nino34(cpc[-1])))
    if dmi:
        lines.append(compare(df["dmi"].rename("dmi_era5"), read_psl_table(dmi[-1], "dmi_psl")))
    s = df.loc["2026-06-01":, ["nino34", "iod_west", "iod_east", "dmi"]]
    lines.append("\n2026 monthly anomalies (K):")
    lines.append(s.round(2).to_string())
    text = "\n".join(lines)
    (out / "indices_check.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
