import importlib.util

import numpy as np
import pandas as pd
import xarray as xr

spec = importlib.util.spec_from_file_location("mf", "scripts/19_moisture_flux.py")
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)

LAT = np.arange(-15, 20.01, 0.25)
LON = np.arange(22, 52.01, 0.25)


def field(qu, qv):
    return (xr.DataArray(qu, dims=("lat", "lon"), coords={"lat": LAT, "lon": LON}),
            xr.DataArray(qv, dims=("lat", "lon"), coords={"lat": LAT, "lon": LON}))


def test_uniform_flow_has_no_net_inflow():
    qu, qv = field(np.full((LAT.size, LON.size), -150.0), np.full((LAT.size, LON.size), 40.0))
    b = mf.boundary_inflow(qu, qv)
    assert float(b["east"]) > 0 and float(b["west"]) < 0          # westward flow enters from the east
    assert abs(float(b["net"])) < 0.05 * abs(float(b["east"]))


def test_converging_flow_matches_its_divergence():
    c = 50.0                                                       # kg/m/s per degree
    lon2, lat2 = np.meshgrid(LON, LAT)
    qu, qv = field(-c * (lon2 - 38.0), -c * (lat2 - 0.0))
    deg = mf.R_EARTH * np.deg2rad(1.0)
    phi = np.deg2rad(lat2)
    # div Q = d(qu)/dx + d(qv cos phi)/(R cos phi dphi)
    div = -c / (deg * np.cos(phi)) + (-c / deg) - (-c * lat2) * np.tan(phi) / mf.R_EARTH
    conv = xr.DataArray(-div * 86400.0, dims=("lat", "lon"), coords={"lat": LAT, "lon": LON})
    net = float(mf.boundary_inflow(qu, qv)["net"])
    expect = float(mf.box_mean(conv))
    assert net > 0 and abs(net - expect) / expect < 0.08


def test_pick_finds_names_and_param_ids():
    ds = xr.Dataset({"p84.162": ("x", [1.0]), "a": ("x", [2.0])})
    ds["a"].attrs["GRIB_paramId"] = 162071
    assert float(mf.pick(ds, "vimd")[0]) == 1.0 and float(mf.pick(ds, "qu")[0]) == 2.0


def synthetic_monthly(seed=0):
    rng = np.random.default_rng(seed)
    years = np.arange(1991, 2027)
    shape = (years.size, 2, LAT.size, LON.size)
    base_u = -120 + rng.normal(0, 5, shape)
    conv = 2 + rng.normal(0, 0.3, shape)
    yi = list(years).index(2026)
    conv[yi, 1] -= 3.0                                            # dry November 2026
    base_u[yi, 1] += 60                                           # weaker easterly inflow
    for y in mf.WET:
        conv[list(years).index(y)] += 2.0
    ds = xr.Dataset({"qu": (("year", "month", "lat", "lon"), base_u),
                     "qv": (("year", "month", "lat", "lon"), rng.normal(0, 5, shape)),
                     "conv": (("year", "month", "lat", "lon"), conv),
                     "tcwv": (("year", "month", "lat", "lon"), 40 + rng.normal(0, 1, shape))},
                    coords={"year": years, "month": [10, 11], "lat": LAT, "lon": LON})
    rain = pd.DataFrame([{"year": y, "month": m, "rain_era5": 3 + float(conv[i, j].mean()) / 2}
                         for i, y in enumerate(years) for j, m in enumerate([10, 11])])
    return ds, rain


def test_budget_summary_and_figure(tmp_path):
    ds, rain = synthetic_monthly()
    df = mf.budget_table(ds, rain)
    nov26 = df[(df.year == 2026) & (df.month == 11)].iloc[0]
    assert nov26["conv_anom"] < -2.5 and nov26["in_east_anom"] < 0
    text = mf.write_summary(df, tmp_path / "s.txt")
    assert "2026 convergence rank: 1 of 36" in text and "tcwv" in text
    cfg = {"domain": {"south": -15.0, "north": 20.0, "west": 22.0, "east": 52.0}}
    mf.HAVE_CARTOPY = False
    mf.figure(mf.anomaly_maps(ds), df, cfg, tmp_path / "m.png")
    assert (tmp_path / "m.png").stat().st_size > 20000
