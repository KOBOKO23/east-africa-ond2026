"""KMD daily station observations: loading and simple aggregation.

Conventions (KMD):
- Rainfall is the 24 h total read at 06 EAT and filed under the day it was read.
- Trace (TR) is stored as rain_mm = 0.0 with rain_trace = 1.
- An empty value means no observation on the form.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

RAIN_DAY_MM = 1.0


def load_daily(csv_path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=["date"])
    for col in ("rain_mm", "tmax_c", "tmin_c"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["rain_trace"] = df["rain_trace"].fillna(0).astype(int)
    df["qc_note"] = df["qc_note"].fillna("")
    return df


def check(df: pd.DataFrame) -> pd.DataFrame:
    """Rows that fail basic physical checks. Flags only; nothing is changed."""
    problems = []
    bad = df[df["rain_mm"] < 0]
    problems.append(bad.assign(check="negative rainfall"))
    bad = df[df["rain_mm"] > 250]
    problems.append(bad.assign(check="daily rainfall above 250 mm"))
    bad = df[(df["tmin_c"].notna()) & (df["tmax_c"].notna()) & (df["tmin_c"] >= df["tmax_c"])]
    problems.append(bad.assign(check="Tmin not below Tmax"))
    bad = df[(df["tmax_c"] < 10) | (df["tmax_c"] > 45)]
    problems.append(bad.assign(check="Tmax outside 10 to 45 C"))
    bad = df[(df["tmin_c"] < 0) | (df["tmin_c"] > 32)]
    problems.append(bad.assign(check="Tmin outside 0 to 32 C"))
    out = pd.concat(problems, ignore_index=True)
    return out.sort_values(["check", "station_code", "date"]).reset_index(drop=True)


def monthly(df: pd.DataFrame, rain_day_mm: float = RAIN_DAY_MM) -> pd.DataFrame:
    """Monthly totals, rain days and temperature means per station."""
    d = df.copy()
    d["month"] = d["date"].dt.to_period("M")
    d["rain_day"] = d["rain_mm"] >= rain_day_mm
    g = d.groupby(["station_code", "station_name", "month"])
    out = g.agg(
        rain_total_mm=("rain_mm", "sum"),
        rain_days=("rain_day", "sum"),
        rain_obs_days=("rain_mm", "count"),
        rain_max_mm=("rain_mm", "max"),
        tmax_mean_c=("tmax_c", "mean"),
        tmin_mean_c=("tmin_c", "mean"),
        tmax_obs_days=("tmax_c", "count"),
        tmin_obs_days=("tmin_c", "count"),
    ).reset_index()
    # a month with no rainfall observations gets NaN, not 0
    out.loc[out["rain_obs_days"] == 0, ["rain_total_mm", "rain_max_mm"]] = float("nan")
    out["month"] = out["month"].astype(str)
    return out


def season_totals(df: pd.DataFrame, months=(10, 11, 12)) -> pd.DataFrame:
    """Seasonal rainfall total and observed day count per station for the given months."""
    d = df[df["date"].dt.month.isin(months)]
    g = d.groupby(["station_code", "station_name"])
    return g.agg(
        rain_total_mm=("rain_mm", "sum"),
        rain_obs_days=("rain_mm", "count"),
        first_date=("date", "min"),
        last_date=("date", "max"),
    ).reset_index()
