import importlib.util

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("mc", "scripts/14_mjo_composites.py")
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)


def synthetic(seed=0):
    """Rain series where phases 2 and 3 add +2 mm/day in the highlands, nothing elsewhere."""
    rng = np.random.default_rng(seed)
    t = pd.DatetimeIndex([d for y in range(1991, 2027) for d in pd.date_range(f"{y}-08-01", f"{y}-12-31")])
    phase = rng.integers(1, 9, len(t)).astype(float)
    amp = rng.uniform(0.2, 2.5, len(t))
    rmm = pd.DataFrame({"phase": phase, "amplitude": amp}, index=t)
    seas = 3 + 2 * np.sin(np.pi * (t.dayofyear.values - 213) / 153)
    base = pd.DataFrame({k: seas + rng.normal(0, 1.0, len(t)) for k in mc.REGIONS}, index=t)
    boost = ((phase == 2) | (phase == 3)) & (amp >= 1)
    base["highlands"] += 2.0 * boost
    return base, rmm


def test_composite_recovers_the_phase_signal():
    df, rmm = synthetic()
    anom, clim = mc.anomalies(df, (1991, 2020))
    t = mc.composites(anom, clim, rmm, np.random.default_rng(1)).set_index(["region", "phase"])
    # the boosted phases are well above the others and significant
    for p in ("P2", "P3"):
        assert t.loc[("highlands", p), "anom_mm_day"] > 1.3
        assert t.loc[("highlands", p), "p_value"] < 0.01
    for p in ("P5", "P6", "P7"):
        assert t.loc[("highlands", p), "anom_mm_day"] < 0
    # no signal in the other regions
    assert t.loc["coast", "anom_mm_day"].abs().max() < 0.4
    assert t.loc[("coast", "P2"), "p_value"] > 0.01
    # 2026 is kept apart and has its own days
    assert t.loc["kenya", "n_days_2026"].sum() == 92
    assert t["years"].iloc[0] == "1991-2025"


def test_block_null_centred_on_zero():
    vals = np.random.default_rng(3).normal(0, 1, 5000)
    null = mc.block_null(vals, 40, np.random.default_rng(4))
    assert abs(null.mean()) < 0.05 and 0.1 < null.std() < 0.25


def test_figure_draws(tmp_path):
    df, rmm = synthetic()
    anom, clim = mc.anomalies(df, (1991, 2020))
    t = mc.composites(anom, clim, rmm, np.random.default_rng(1))
    t2 = t.copy(); t2["anom_mm_day"] *= 0.8
    table = pd.concat([t.assign(product="CHIRPS v3"), t2.assign(product="ERA5")])
    mc.figure(table, tmp_path / "f.png")
    assert (tmp_path / "f.png").stat().st_size > 10000
