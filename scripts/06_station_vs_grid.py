"""Compare KMD station rainfall with gridded products at the station points.

Products and their role
- validation (independent of the KMD gauges in this period, as far as is known):
  TAMSAT v3.1 (rfe_filled), IMERG V07 Late (no gauge correction), ERA5 (reanalysis)
- consistency check only: CHIRPS v3, which blends Kenyan GTS station reports, so
  agreement with KMD is partly by construction.

Day matching
- The KMD daily records file the 24 h ending at 06 EAT (03 UTC) under the PREVIOUS day,
  the day most of the rain fell: KMD day D covers 03 UTC on D to 03 UTC on D+1.
  This was established from the data (9 Dec 2026): CHIRPS and TAMSAT day D correlate
  with KMD day D at 0.44 and 0.34, against 0.25 and 0.19 for product day D-1.
- CHIRPS and IMERG day D (00 to 24 UTC) overlap KMD day D for 21 h; TAMSAT day D
  (06:15 UTC on D to 06:15 UTC on D+1, file attribute day_begins) for 20.75 h.
  All three are matched on the same date.
- ERA5 tp_kmd uses the KMD window (03 to 03 UTC) labelled by its start day: no shift.
- A lag table keeps checking this: daily correlation with KMD for product day D-1, D
  and D+1. The matched offset (D) should give the highest correlation for every product.
- Monthly totals use the KMD months; a station month counts only when KMD and the
  product both have at least 25 days.

Output in $EA_DATA/processed/verification/:
  station_vs_grid_daily.csv, station_vs_grid_monthly.csv,
  station_vs_grid_summary.csv, station_vs_grid_lags.csv

GTS split: stations whose SYNOP reports reached ECMWF over the GTS in 2016 to 2025
(config/stations_kmd.csv, column gts: yes = all 10 years, partial = some years, likely =
position to confirm; from the VINO wind records, matched within 4 km) can be inside
gauge-based products (CHIRPS; IMERG Final through GPCC). The summary is given for all stations, the
GTS stations and the others; a product that scores much better on the GTS stations owes
part of its agreement to those reports, and the non-GTS score is the fair one.

Run:  source env.sh && python3 scripts/06_station_vs_grid.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from ea_ond2026 import config, kmd, stations

MIN_DAYS = 25


def latest_wins(files) -> xr.DataArray | None:
    """Join files in order; where days repeat, the later file wins."""
    parts = [xr.open_dataset(f) for f in files]
    if not parts:
        return None
    das = [p["precip"] if "precip" in p else p[list(p.data_vars)[0]] for p in parts]
    da = xr.concat(das, dim="time").sortby("time", ascending=True)
    t = da["time"].values
    order = np.arange(len(t))
    keep = pd.Series(order, index=t).groupby(level=0).last().values
    return da.isel(time=np.sort(keep))


def chirps_2026(cfg):
    folder = config.path(cfg, "raw", "chirps")
    return latest_wins(sorted(folder.glob("chirps3_prelim_*_2026_ea.nc")) +
                       sorted(folder.glob("chirps3_final_*_2026_ea.nc")))


def tamsat_2026(cfg):
    return latest_wins(sorted(config.path(cfg, "raw", "tamsat").glob("tamsat31_p25_2026_ea.nc")))


def imerg_2026(cfg):
    return latest_wins(sorted(config.path(cfg, "raw", "imerg").glob("imerg_late_v07_2026_ea.nc")))


def era5_2026(cfg):
    f = config.path(cfg, "processed", "rainfall", "era5_tp_daily_2026.nc")
    return xr.open_dataset(f)["tp_kmd"] if f.exists() else None


# name: (loader, days added to the product date to match the KMD label, role)
PRODUCTS = {
    "tamsat": (tamsat_2026, 0, "validation"),
    "imerg": (imerg_2026, 0, "validation"),
    "era5": (era5_2026, 0, "validation"),
    "chirps": (chirps_2026, 0, "consistency"),
}
LAGS = (-1, 0, 1)


def main() -> None:
    cfg = config.load()
    obs = kmd.load_daily(config.path(cfg, "raw", "kmd", "kmd_daily_2026.csv"))
    st = stations.load()
    outdir = config.path(cfg, "processed", "verification")
    outdir.mkdir(parents=True, exist_ok=True)

    daily = obs[["date", "station_code", "station_name", "rain_mm"]].rename(columns={"rain_mm": "kmd"})
    used, lag_rows = [], []
    for name, (loader, shift, role) in PRODUCTS.items():
        da = loader(cfg)
        if da is None:
            continue
        g = stations.at_stations(da, st).rename(columns={"value": name})
        for lag in LAGS:            # lag 0 is the matched day; -1 and +1 are the neighbours
            t = g.copy()
            t["date"] = t["date"] + pd.Timedelta(days=shift + lag)
            m = obs[["date", "station_code", "rain_mm"]].merge(t, on=["date", "station_code"]).dropna()
            lag_rows.append({"product": name, "role": role,
                             "product_day_vs_kmd_label": f"D{-(shift + lag):+d}".replace("+0", ""),
                             "matched": lag == 0, "pairs": len(m),
                             "daily_corr": m["rain_mm"].corr(m[name]) if len(m) > 2 else np.nan})
        g["date"] = g["date"] + pd.Timedelta(days=shift)
        daily = daily.merge(g, on=["date", "station_code"], how="left")
        used.append(name)
    if not used:
        print("No 2026 gridded rainfall on disk yet. Nothing to compare.")
        return
    lags = pd.DataFrame(lag_rows)
    lags.to_csv(outdir / "station_vs_grid_lags.csv", index=False, float_format="%.3f")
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

    gts = dict(zip(st["station_code"], st["gts"])) if "gts" in st else {}
    on_gts = {c for c, g in gts.items() if g in ("yes", "likely", "partial")}
    subsets = {"all": None, "gts": on_gts, "non_gts": set(gts) - on_gts} if gts else {"all": None}
    summ = []
    for sub, codes in subsets.items():
        dsub = daily if codes is None else daily[daily["station_code"].isin(codes)]
        msub = mon if codes is None else mon[mon["station_code"].isin(codes)]
        for p in used:
            d = dsub.dropna(subset=["kmd", p])
            m = msub.dropna(subset=[f"{p}_mm"])
            if d.empty:
                continue
            summ.append({
                "product": p,
                "role": PRODUCTS[p][2],
                "stations": sub,
                "n_stations": d["station_code"].nunique(),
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
    print("\nDaily correlation by day offset (the matched offset should be highest):")
    print(lags.pivot(index="product", columns="product_day_vs_kmd_label", values="daily_corr").round(3).to_string())
    print(f"\nwrote {outdir}")


if __name__ == "__main__":
    main()
