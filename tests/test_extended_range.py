import datetime as dt
import importlib.util

import numpy as np
import pandas as pd
import xarray as xr

spec = importlib.util.spec_from_file_location("er", "scripts/17_extended_range.py")
er = importlib.util.module_from_spec(spec)
spec.loader.exec_module(er)


def test_target_weeks_are_mondays_within_46_days():
    s = dt.date(2026, 11, 3)                       # a Tuesday
    weeks = er.target_weeks(s)
    assert weeks[0] == (dt.date(2026, 11, 9), 6)
    assert all(T.weekday() == 0 for T, _ in weeks)
    assert all(0 <= L <= 39 and L + 7 <= 46 for _, L in weeks)
    assert list(er.lead_week([0, 6, 7, 13, 14, 39])) == [1, 1, 2, 2, 3, 6]


def test_week_total_differences_the_accumulation():
    steps = pd.to_timedelta(np.arange(0, 1105, 24), unit="h")
    acc = xr.DataArray(np.arange(47) * 2.0, dims="step", coords={"step": steps})   # 2 mm/day
    assert float(er.week_total(acc, 5)) == 14.0


def test_probs_rps_and_categories():
    t1, t2 = er.terciles(np.arange(1, 301))
    assert abs(t1 - 100.67) < 0.5 and abs(t2 - 200.33) < 0.5
    p = er.probs(np.r_[np.zeros(50), np.full(50, 500)], t1, t2)
    assert np.allclose(p, [0.5, 0, 0.5])
    assert er.rps([1, 0, 0], 0) == 0 and er.rps([0, 0, 1], 0) == 2
    assert abs(er.RPS_CLIM[1] - 2 / 9) < 1e-12
    assert er.category(50, t1, t2) == 0 and er.category(150, t1, t2) == 1


def test_leave_one_out_skill_rewards_a_forecast_that_follows_the_obs():
    rng = np.random.default_rng(0)
    signal = rng.normal(0, 10, 20)
    obs = 30 + signal + rng.normal(0, 3, 20)
    good = 30 + signal[:, None] + rng.normal(0, 3, (20, 11))
    bad = 30 + rng.normal(0, 10, (20, 11))
    g, b = er.loo_hindcast(good, obs), er.loo_hindcast(bad, obs)
    assert er.corr(g["fc_anom"], g["obs_anom"]) > 0.8
    assert er.rpss(g["rps"], g["rps_clim"]) > 0.3
    assert er.rpss(b["rps"], b["rps_clim"]) < 0.1


def synthetic_start(s, years=range(2006, 2026), wet_nov=True, seed=0):
    """Cache-like dataset; the forecast sees the observed November anomaly only at week 1."""
    rng = np.random.default_rng(seed)
    weeks = er.target_weeks(s)
    nw, nr = len(weeks), len(er.REGIONS)
    hd = pd.DatetimeIndex([dt.date(y, s.month, s.day) for y in years])
    fc = np.empty((nw, nr, 101))
    for i, (T, L) in enumerate(weeks):
        shift = -14 if (T.month == 11 and L < 7) else 0
        fc[i] = 30 + shift + rng.normal(0, 5, (nr, 101))
    ds = xr.Dataset(
        {"fc_reg": (("week", "region", "member"), fc),
         "hc_reg": (("week", "region", "year", "hmember"), 30 + rng.normal(0, 5, (nw, nr, len(hd), 11))),
         "fc_map": (("week", "lat", "lon"), np.full((nw, 3, 3), 25.0)),
         "hc_map": (("week", "lat", "lon"), np.full((nw, 3, 3), 30.0)),
         "L": (("week",), np.array([L for _, L in weeks]))},
        coords={"week": pd.DatetimeIndex([T for T, _ in weeks]), "region": list(er.REGIONS),
                "year": hd.year.values, "hdate": (("year",), hd.values),
                "lat": [-1.0, -0.5, 0.0], "lon": [36.0, 36.5, 37.0]})
    return ds


def test_tables_and_figures(tmp_path):
    starts = {s: synthetic_start(s, seed=i) for i, s in
              enumerate([dt.date(2026, 10, d) for d in range(1, 32, 2)] +
                        [dt.date(2026, 11, d) for d in range(1, 30, 2)])}
    t_index = pd.date_range("2006-08-01", "2027-03-31")
    rng = np.random.default_rng(5)
    base = rng.normal(30 / 7, 0.7, (len(t_index), len(er.REGIONS)))
    dry = (t_index.year == 2026) & (t_index.month == 11)
    base[dry] -= 2.0
    obs = pd.DataFrame(base, index=t_index, columns=list(er.REGIONS))
    obs.loc[obs.index > "2026-12-06"] = np.nan
    t, h = er.build_tables(starts, {"chirps": obs, "era5": obs * 1.1})
    assert len(t) and len(h)
    nov = t[(t["product"] == "chirps") & (t.region == "kenya") & (t.month == 11)]
    # the dry November is observed, and seen at week 1 only
    assert nov["obs_anom_mm_day"].mean() < -1.0
    w1 = nov[nov.lead_week == 1]
    w3 = nov[nov.lead_week == 3]
    assert w1["p_below"].mean() > 0.8 and w3["p_below"].mean() < 0.6
    assert er.rpss(w1["rps"], w1["rps_clim"]) > er.rpss(w3["rps"], w3["rps_clim"])
    hs = er.hindcast_skill(h)
    s26 = er.skill_2026(t)
    er.write_summary(t, hs, s26, tmp_path / "s.txt")
    assert "Kenya, CHIRPS v3" in (tmp_path / "s.txt").read_text()
    er.fig_weekly(t, hs, tmp_path / "w.png")
    assert (tmp_path / "w.png").stat().st_size > 10000
    grid = xr.DataArray(np.full((len(t_index), 3, 3), 4.0), dims=("time", "lat", "lon"),
                        coords={"time": t_index, "lat": [-1.0, -0.5, 0.0], "lon": [36.0, 36.5, 37.0]})
    er.HAVE_CARTOPY = False          # no coastline download in tests
    er.fig_maps(starts, grid, ["2026-11-09", "2026-11-23"], tmp_path / "m.png")
    assert (tmp_path / "m.png").stat().st_size > 10000
