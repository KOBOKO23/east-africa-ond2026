"""Monthly and OND summaries of the KMD station data, plus a basic QC report.

Input : $EA_DATA/raw/kmd/kmd_daily_2026.csv
Output: $EA_DATA/processed/rainfall/kmd_monthly_2026.csv
        $EA_DATA/processed/rainfall/kmd_ond_2026.csv
        $EA_DATA/processed/rainfall/kmd_qc_report.csv

Run:   source env.sh && python3 scripts/01_kmd_summary.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ea_ond2026 import config, kmd


def main() -> None:
    cfg = config.load()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", default=str(config.path(cfg, "raw", "kmd", "kmd_daily_2026.csv")))
    ap.add_argument("--outdir", default=str(config.path(cfg, "processed", "rainfall")))
    ap.add_argument("--top", type=int, default=None, help="list only the N wettest stations")
    args = ap.parse_args()

    df = kmd.load_daily(args.input)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    mon = kmd.monthly(df)
    mon.to_csv(out / "kmd_monthly_2026.csv", index=False, float_format="%.1f")

    ond = kmd.season_totals(df, months=cfg["season"]["core_months"])
    ond.to_csv(out / "kmd_ond_2026.csv", index=False, float_format="%.1f")

    qc = kmd.check(df)
    qc.to_csv(out / "kmd_qc_report.csv", index=False)

    flagged = (df["qc_note"] != "").sum()
    print(f"stations           : {df['station_code'].nunique()}")
    print(f"days               : {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"transcription flags: {flagged}")
    print(f"QC check failures  : {len(qc)}")
    print(f"wrote              : {out}")
    print()
    print("OND rainfall so far (mm), wettest first:")
    show = ond.sort_values("rain_total_mm", ascending=False).head(args.top or len(ond))
    for _, r in show.iterrows():
        print(f"  {r['station_name']:<20} {r['rain_total_mm']:7.1f}   ({r['rain_obs_days']} days)")


if __name__ == "__main__":
    main()
