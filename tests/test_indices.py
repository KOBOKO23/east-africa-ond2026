import importlib.util

import numpy as np
import pandas as pd
import xarray as xr

spec = importlib.util.spec_from_file_location("ci", "scripts/13_climate_indices.py")
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)


def field(years=(1990, 2026)):
    t = pd.date_range(f"{years[0]}-01-01", f"{years[1]}-11-01", freq="MS")
    lat = np.arange(30, -30.1, -1.0)              # north to south, as MARS writes it
    lon = np.arange(-180, 180, 1.0)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    base = 27 + np.cos(2 * np.pi * (t.month.values - 1) / 12)[:, None, None]   # seasonal cycle
    sst = np.broadcast_to(base, (len(t),) + LA.shape).copy()
    # anomaly signals: +2 K in Nino3.4 and +1 K in the west pole in 2026, east pole +0.3 K
    is26 = (t.year == 2026)[:, None, None]
    sst += 2.0 * is26 * ((abs(LA) <= 5) & (LO >= -170) & (LO <= -120))
    sst += 1.0 * is26 * ((abs(LA) <= 10) & (LO >= 50) & (LO <= 70))
    sst += 0.3 * is26 * ((LA >= -10) & (LA <= 0) & (LO >= 90) & (LO <= 110))
    sst[:, (LA > 0) & (LO > 20) & (LO < 40)] = np.nan             # some land
    return xr.DataArray(sst, dims=("time", "latitude", "longitude"),
                        coords={"time": t, "latitude": lat, "longitude": lon})


def test_indices_recover_known_anomalies():
    df = ci.build(field())
    oct26 = df.loc["2026-10-01"]
    assert abs(oct26["nino34"] - 2.0) < 1e-6
    assert abs(oct26["iod_west"] - 1.0) < 1e-6
    assert abs(oct26["iod_east"] - 0.3) < 1e-6
    assert abs(oct26["dmi"] - 0.7) < 1e-6
    assert abs(df.loc["2005-03-01", "nino34"]) < 1e-6           # no anomaly outside 2026


def test_longitudes_0_360_give_the_same_result():
    f = field()
    g = f.assign_coords(longitude=(f.longitude % 360)).sortby("longitude")
    a, b = ci.build(f), ci.build(g)
    assert np.allclose(a["nino34"], b["nino34"]) and np.allclose(a["dmi"], b["dmi"])


def test_readers(tmp_path):
    p = tmp_path / "cpc.txt"
    p.write_text(" YR   MON  NINO1+2   ANOM   NINO3    ANOM   NINO4    ANOM NINO3.4    ANOM\n"
                 "2026   9   24.10    1.50   28.00    2.40   30.10    1.20   29.70    2.90\n")
    assert ci.read_cpc_nino34(p).iloc[0] == 2.9
    q = tmp_path / "dmi.txt"
    q.write_text("  1870  2026\n2026 " + " ".join(["0.1"] * 9) + " -9999.000 -9999.000 -9999.000\n -9999\n DMI\n")
    s = ci.read_psl_table(q, "dmi_psl")
    assert len(s) == 9 and s.iloc[0] == 0.1
