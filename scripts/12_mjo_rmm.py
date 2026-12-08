"""MJO index (RMM) from ERA5, checked against the published BoM index.

Input GRIB (from 02_era5_requests.py, groups mjo_u and mjo_olr), 15S to 15N, 2.5 deg:
  $EA_DATA/raw/era5/mjo_u/    u at 850 and 200 hPa, 00/06/12/18 UTC
  $EA_DATA/raw/era5/mjo_olr/  top net thermal radiation (forecast), for OLR
BoM index for the check: newest $EA_DATA/raw/indices/rmm_*.txt (11_get_indices.py)

Output in $EA_DATA/processed/drivers/:
  mjo_inputs_daily.nc   daily OLR, u850, u200 averaged over 15S to 15N (cached)
  rmm_era5.csv          date, rmm1, rmm2, amplitude, phase
  rmm_era5_check.txt    correlation with BoM RMM1/RMM2, phase agreement, EOF variance
  rmm_eofs.nc           the two combined EOFs (for the methods figure)

Run:  source env.sh && python3 scripts/12_mjo_rmm.py [--rebuild-inputs]
"""

from __future__ import annotations

import argparse
import re

import pandas as pd
import xarray as xr

from ea_ond2026 import config, era5, mjo


def year_files(folder, group):
    """{year: file}; when a year is split (final and preliminary), the files are joined later."""
    out = {}
    for f in sorted(folder.glob(f"era5_{group}_*.grib")):
        m = re.search(rf"era5_{group}_(\d{{4}})", f.name)
        out.setdefault(int(m.group(1)), []).append(f)
    return out


def build_inputs(cfg, target):
    raw = config.path(cfg, "raw", "era5")
    ufiles = year_files(raw / "mjo_u", "mjo_u")
    ofiles = year_files(raw / "mjo_olr", "mjo_olr")
    if not ufiles or not ofiles:
        raise SystemExit("No MJO GRIB yet (groups mjo_u and mjo_olr). Run the MARS job first.")
    u_parts = []
    for y in sorted(ufiles):
        files = sorted(ufiles[y], key=lambda p: (p.stem.endswith("_e1"), p.name))  # final last, wins
        d = era5.analysis_daily(files)["u"]
        u_parts.append(mjo.lat_mean(d).load())
        print(f"u {y}", flush=True)
    u = xr.concat(u_parts, dim="time").sortby("time")
    lev = "isobaricInhPa" if "isobaricInhPa" in u.dims else "level"
    olr_parts = []
    for y in sorted(ofiles):
        files = sorted(ofiles[y], key=lambda p: (p.stem.endswith("_e1"), p.name))   # final last, wins
        olr_parts.append(mjo.lat_mean(mjo.olr_daily(files, y, ofiles.get(y - 1))).load())
        print(f"olr {y}", flush=True)
    olr = xr.concat(olr_parts, dim="time").sortby("time")
    ds = xr.Dataset({"olr": olr, "u850": u.sel({lev: 850}, drop=True), "u200": u.sel({lev: 200}, drop=True)})
    target.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(target)
    return ds


def main() -> None:
    cfg = config.load()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rebuild-inputs", action="store_true")
    ap.add_argument("--base", nargs=2, type=int, default=[1979, 2020])
    args = ap.parse_args()
    out = config.path(cfg, "processed", "drivers")
    out.mkdir(parents=True, exist_ok=True)
    inp = out / "mjo_inputs_daily.nc"
    ds = xr.open_dataset(inp).load() if inp.exists() and not args.rebuild_inputs else build_inputs(cfg, inp)

    bom_files = sorted(config.path(cfg, "raw", "indices").glob("rmm_*.txt"))
    ref = mjo.read_bom(bom_files[-1]) if bom_files else None
    df, info = mjo.rmm(ds["olr"], ds["u850"], ds["u200"], *args.base, reference=ref)
    df.to_csv(out / "rmm_era5.csv", float_format="%.4f")
    xr.Dataset({k: (("mode", "longitude"), v) for k, v in info["eofs"].items()},
               coords={"mode": [1, 2], "longitude": info["longitude"]}).to_netcdf(out / "rmm_eofs.nc")

    lines = [f"RMM from ERA5, base {args.base[0]} to {args.base[1]}",
             f"variance explained by EOF1, EOF2: {info['variance_explained'][0]:.3f}, {info['variance_explained'][1]:.3f}",
             "normalisation factors: " + ", ".join(f"{k} {v:.3f}" for k, v in info["norm_factors"].items())]
    if "corr_rmm1" in info:
        lines += [f"BoM file: {bom_files[-1].name}, overlap {info['overlap_days']} days",
                  f"EOF pair rotated by {info['rotation_deg']:.1f} deg to match BoM"
                  + (" (with reflection)" if info["reflection"] else ""),
                  f"correlation with BoM: RMM1 {info['corr_rmm1']:.3f}, RMM2 {info['corr_rmm2']:.3f}",
                  f"same phase on days with amplitude >= 1 in both: {100 * info['phase_agreement_strong_days']:.1f}%"]
    else:
        lines.append("No BoM index found: EOF order and sign not checked.")
    s = df.loc["2026-09-01":]
    lines.append("\n2026 from 1 Sep: days per phase with amplitude >= 1 (weak days separately)")
    strong = s[s["amplitude"] >= 1]
    for m in (9, 10, 11, 12):
        mm = strong[strong.index.month == m]
        if len(s[s.index.month == m]):
            counts = mm["phase"].value_counts().sort_index()
            weak = int((s[s.index.month == m]["amplitude"] < 1).sum())
            lines.append(f"  {pd.Timestamp(2026, m, 1):%b}: " +
                         ", ".join(f"P{int(p)} {n}" for p, n in counts.items()) + f"; weak {weak}")
    text = "\n".join(lines)
    (out / "rmm_era5_check.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
