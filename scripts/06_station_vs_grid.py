"""Compare KMD station rainfall with gridded products at the station points.

Products: CHIRPS v3 (final, plus prelim where final is not yet out) and ERA5.

Day matching
- A KMD reading on day D is the 24 h to 06 EAT on D, so most of it fell on D-1.
  CHIRPS days are calendar (UTC) days, so KMD day D is compared with CHIRPS day D-1.
- ERA5 tp_kmd uses the same 03 to 03 UTC window as KMD and the same label.
- Monthly totals are compared on the KMD months; a station month is used only when
  KMD has at least 25 days with a rainfall value.

Output: $EA_DATA/processed/verification/station_vs_grid_daily.csv
        $EA_DATA/processed/verification/station_vs_grid_monthly.csv
        $EA_DATA/processed/verification/station_vs_grid_summary.csv

Run:  source env.sh && python3 scripts/06_station_vs_grid.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from ea_ond2026 import config, kmd, stations

MIN_DAYS = 25


def chirps_2026(cfg) -> xr.DataArray | None:
    folder = config.path(cfg, "raw", "chirps")
    final = sorted(folder.glob("chirps3_final_*_2026_ea.nc"))
    prelim = sorted(folder.glob("chirps3_prelim_*_2026_ea.nc"))
    parts = [xr.open_dataset(f) for f in prelim + final]        # final last, so it wins
    if not parts:
        return None
    das = [p[list(p.data_vars)[0]] for p in parts]
    da = xr.concat(das, dim="time").sortby("time")
    _, idx = np.unique(da["time"].values[::-1], return_index=True)
    return da.isel(time=np.sort(len(da["time"]) - 1 - idx))


def era5_2026(cfg) -> xr.DataArray | None:
    f = config.path(cfg, "processed", "rainfall", "era5_tp_daily_2026.nc")
    return xr.open_dataset(f)["tp_kmd"] if f.exists() else None


def main() -> None:
    cfg = config.load()
    obs = kmd.load_daily(config.path(cfg, "raw", "kmd", "kmd_daily_2026.csv"))
    st = stations.load()
    outdir = config.path(cfg, "processed", "verification")
    outdir.mkdir(parents=True, exist_ok=True)

    daily = obs[["date", "station_code", "station_name", "rain_mm"]].rename(columns={"rain_mm": "kmd"})
    used = []
    ch = chirps_2026(cfg)
    if ch is not None:
        g = stations.at_stations(ch, st)
        g["date"] = g["date"] + pd.Timedelta(days=1)            # CHIRPS D-1 matched to KMD D
        daily = daily.merge(g.rename(columns={"value": "chirps"}), on=["date", "station_code"], how="left")
        used.append("chirps")
    e5 = era5_2026(cfg)
    if e5 is not None:
        g = stations.at_stations(e5, st)
        daily = daily.merge(g.rename(columns={"value": "era5"}), on=["date", "station_code"], how="left")
        used.append("era5")
    if not used:
        print("No 2026 gridded rainfall on disk yet (CHIRPS or ERA5). Nothing to compare.")
        return
    daily.to_csv(outdir / "station_vs_grid_daily.csv", index=False, float_format="%.2f")

    daily["month"] = daily["date"].dt.to_period("M").astype(str)
    rows = []
    for (code, name, month), d in daily.groupby(["station_code", "station_name", "month"]):
        ok = d["kmd"].notna()
        if ok.sum() < MIN_DAYS:
            continue
        row = {"station_code": code, "station_name": name, "month": month,
               "kmd_days": int(ok.sum()), "kmd_mm": d.loc[ok, "kmd"].sum()}
        for p in used:
            both = ok & d[p].notna()
            row[f"{p}_days"] = int(both.sum())
            row[f"{p}_mm"] = d.loc[both, p].sum() if both.sum() >= MIN_DAYS else np.nan
            row[f"kmd_mm_on_{p}_days"] = d.loc[both, "kmd"].sum() if both.sum() >= MIN_DAYS else np.nan
        rows.append(row)
    mon = pd.DataFrame(rows)
    mon.to_csv(outdir / "station_vs_grid_monthly.csv", index=False, float_format="%.1f")

    summ = []
    for p in used:
        d = daily.dropna(subset=["kmd", p])
        m = mon.dropna(subset=[f"{p}_mm"])
        if d.empty:
            continue
        summ.append({
            "product": p,
            "daily_pairs": len(d),
            "daily_corr": d["kmd"].corr(d[p]),
            "daily_bias_mm": (d[p] - d["kmd"]).mean(),
            "rain_day_hit_rate": ((d[p] >= 1) & (d["kmd"] >= 1)).sum() / max((d["kmd"] >= 1).sum(), 1),
            "monthly_pairs": len(m),
            "monthly_corr": m[f"kmd_mm_on_{p}_days"].corr(m[f"{p}_mm"]) if len(m) > 2 else np.nan,
            "monthly_bias_pct": 100 * (m[f"{p}_mm"].sum() / m[f"kmd_mm_on_{p}_days"].sum() - 1) if len(m) else np.nan,
        })
    s = pd.DataFrame(summ)
    s.to_csv(outdir / "station_vs_grid_summary.csv", index=False, float_format="%.3f")
    print(s.to_string(index=False))
    print(f"\nwrote {outdir}")


if __name__ == "__main__":
    main()
