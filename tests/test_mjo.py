import numpy as np
import pandas as pd
import xarray as xr

from ea_ond2026 import mjo


def synthetic(years=(1990, 2004), period=45.0, seed=0):
    t = pd.date_range(f"{years[0]}-01-01", f"{years[1]}-12-31")
    lon = np.arange(0, 360, 2.5)
    rng = np.random.default_rng(seed)
    days = np.arange(len(t))
    ang = 2 * np.pi * days / period
    seas = 10 * np.cos(2 * np.pi * t.dayofyear.values / 365.25)[:, None]
    wave = lambda shift: np.cos(np.deg2rad(lon)[None, :] - ang[:, None] + shift)  # noqa: E731
    mk = lambda a, shift, noise: xr.DataArray(  # noqa: E731
        a * wave(shift) + seas + noise * rng.standard_normal((len(t), len(lon))),
        dims=("time", "longitude"), coords={"time": t, "longitude": lon})
    olr = mk(-15.0, 0.0, 10.0) + 230
    u850 = mk(2.0, np.pi / 2, 1.5)
    u200 = mk(-5.0, np.pi / 2, 4.0)
    # "published" reference index: the true wave state
    ref = pd.DataFrame({"rmm1": np.cos(ang), "rmm2": np.sin(ang)}, index=t)
    ref["amplitude"] = 1.0
    ref["phase"] = mjo.phase_of(ref["rmm1"].values, ref["rmm2"].values)
    return olr, u850, u200, ref


def test_phase_convention():
    assert list(mjo.phase_of(np.array([-1, -0.5, 0.5, 1, 1, 0.5, -0.5, -1.0]),
                             np.array([-0.2, -1, -1, -0.2, 0.2, 1, 1, 0.2]))) == [1, 2, 3, 4, 5, 6, 7, 8]


def test_recovers_propagating_signal():
    olr, u850, u200, ref = synthetic()
    df, info = mjo.rmm(olr, u850, u200, 1990, 2004, reference=ref)
    assert info["corr_rmm1"] > 0.95 and info["corr_rmm2"] > 0.95
    assert info["phase_agreement_strong_days"] > 0.9
    assert sum(info["variance_explained"]) > 0.3
    s = df.dropna()
    assert 0.7 < s["amplitude"].median() < 1.6
    # phases advance in order: day-to-day change is 0 or +1 (8 -> 1 counts as +1)
    step = (s["phase"].diff() % 8).dropna()
    assert (step.isin([0, 1])).mean() > 0.9


def test_olr_daily_from_cumulative_ttr(monkeypatch):
    """Constant OLR of 240 W m-2 stored as ERA5 cumulative ttr (negative J m-2)."""
    from ea_ond2026 import era5

    def fake(year, months):
        t = pd.date_range(f"{year}-01-01", f"{year}-12-31 18:00", freq="12h") + pd.Timedelta(hours=6)
        t = t[t.month.isin(months)]
        steps = pd.to_timedelta(np.arange(1, 13), unit="h")
        cum = -240.0 * 3600 * np.arange(1, 13)
        data = np.broadcast_to(cum[None, :, None, None], (len(t), 12, 2, 3)).copy()
        return xr.Dataset({"ttr": (("time", "step", "latitude", "longitude"), data)},
                          coords={"time": t, "step": steps, "latitude": [-2.5, 2.5], "longitude": [0, 2.5, 5]})

    files = {"a": fake(2001, range(1, 13)), "b1": fake(2002, range(1, 10)), "b5": fake(2002, range(10, 13))}
    monkeypatch.setattr(era5, "open_grib", lambda f: files[f])
    o1 = mjo.olr_daily(["a"], 2001)
    assert np.allclose(o1.values, 240.0)
    assert pd.Timestamp(o1.time.values[0]) == pd.Timestamp("2001-01-02")      # 1 Jan incomplete without the year before
    o2 = mjo.olr_daily(["b5", "b1"], 2002, prev_files=["a"])
    t2 = pd.DatetimeIndex(o2.time.values)
    assert t2[0] == pd.Timestamp("2002-01-01") and len(t2) == 365            # split year joined, 1 Jan complete
    assert np.allclose(o2.values, 240.0)


def test_rmm_without_reference():
    olr, u850, u200, _ = synthetic(years=(1990, 1995))
    df, info = mjo.rmm(olr, u850, u200, 1990, 1995)
    assert "corr_rmm1" not in info and df["amplitude"].notna().sum() > 1500
