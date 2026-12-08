import pandas as pd

from ea_ond2026 import kmd


def _frame():
    return pd.DataFrame({
        "date": pd.to_datetime(["2026-10-01", "2026-10-02", "2026-10-03", "2026-11-01"]),
        "station_code": ["A"] * 4,
        "station_name": ["Alpha"] * 4,
        "rain_mm": [0.0, 5.0, None, 12.0],
        "rain_trace": [1, 0, 0, 0],
        "tmax_c": [30.0, 29.0, 28.0, 31.0],
        "tmin_c": [18.0, 30.0, 17.0, 19.0],
        "qc_note": ["", "", "", ""],
    })


def test_monthly_totals_and_rain_days():
    m = kmd.monthly(_frame()).set_index("month")
    assert m.loc["2026-10", "rain_total_mm"] == 5.0
    assert m.loc["2026-10", "rain_days"] == 1
    assert m.loc["2026-10", "rain_obs_days"] == 2


def test_check_flags_tmin_above_tmax():
    q = kmd.check(_frame())
    assert (q["check"] == "Tmin not below Tmax").sum() == 1


def test_season_totals():
    s = kmd.season_totals(_frame())
    assert s.loc[0, "rain_total_mm"] == 17.0
