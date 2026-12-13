# East Africa OND 2026 rainfall study

Evolution, drivers and ECMWF predictability of the October to December 2026
short rains over East Africa, with Kenya as the detailed case study.
Philip Koboko and Linus (Bonn).

Main question: how did OND 2026 rainfall depart from what a strong El Niño and
positive IOD year would predict, and which atmospheric processes explain the
departures?

## Where things live

| What | Mac | Atos |
| --- | --- | --- |
| This repository | `~/east-africa-ond2026` | `~/east-africa-ond2026` (git clone) |
| Data | `$EA_DATA` (default `~/ea_ond2026_data`) | `$HPCPERM/ea_ond2026` |
| Temporary files | `$EA_DATA/work` | `$SCRATCH/ea_ond2026` (purged after 30 days unused) |

`data/raw`, `data/processed` and `data/work` inside the repo are links to those
folders and are never committed.

## First time on Atos

```
cd ~ && git clone https://github.com/KOBOKO23/east-africa-ond2026.git
cd east-africa-ond2026
source env.sh
bash scripts/00_make_dirs.sh
```

Copy the KMD file from the Mac (Mac terminal):

```
scp ~/east-africa-ond2026/data_in/kmd_daily_2026.csv ecm1538@hpc-login:/ec/res4/hpcperm/ecm1538/ea_ond2026/raw/kmd/
```

## Every session

```
cd ~/east-africa-ond2026 && git pull && source env.sh
```

## Scripts, in run order

| Script | Does | Output |
| --- | --- | --- |
| `scripts/00_make_dirs.sh` | Creates data folders and repo links | folders |
| `scripts/status.py` | Shows which data is on disk and how far 2026 reaches | screen |
| `scripts/01_kmd_summary.py` | KMD monthly and OND totals, QC report | `processed/rainfall/kmd_*.csv` |
| `scripts/02_era5_requests.py` | Writes MARS request files for ERA5, 1991 to 2026, Aug to Dec | `work/mars/requests/*.req` |
| `jobs/era5_get.sbatch` | Runs the MARS requests, 8 array tasks sharing them; resubmit to fill gaps | `raw/era5/{pl,sl,tp}/*.grib` |
| `scripts/03_get_chirps.py` | Downloads CHIRPS v3 daily (final, or prelim for recent weeks), cuts to domain | `raw/chirps/*.nc` |
| `scripts/08_get_tamsat.py` | Downloads TAMSAT v3.1 daily 0.25 deg once, cuts to domain and Aug to Dec, one file per year (`--find` to test) | `raw/tamsat/tamsat31_p25_<year>_ea.nc` |
| `scripts/09_get_imerg.py` | IMERG V07 Late daily, domain only (OPeNDAP subset), 2001 to 2026; needs `~/.netrc` for Earthdata (`--test DATE` to test) | `raw/imerg/imerg_late_v07_<year>_ea.nc` |
| `scripts/10_ecmwf_extended_requests.py` | MARS requests for ECMWF extended range forecasts (tp to day 46, Mon and Thu from 1 Sep 2026) and 20 year reforecasts; `--probe` checks MARS first | `raw/ecmwf_fc/ext/*.grib` |
| `scripts/11_get_indices.py` | MJO RMM (BoM), Nino3.4 ERSSTv5 (CPC), DMI HadISST (PSL), raw text with download date | `raw/indices/*.txt` |
| `scripts/12_mjo_rmm.py` | MJO index (RMM, Wheeler and Hendon 2004) from ERA5 OLR, u850, u200 over 15S to 15N; EOF pair aligned to and checked against BoM RMM | `processed/drivers/rmm_era5*.{csv,txt}` |
| `scripts/13_climate_indices.py` | Nino3.4, IOD west and east poles and DMI from ERA5 monthly SST (1991 to 2020 anomalies), checked against NOAA CPC and PSL | `processed/drivers/indices_era5.csv`, `indices_check.txt` |
| `scripts/14_mjo_composites.py` | OND rainfall anomaly by MJO phase over Kenya regions (composite years, block bootstrap significance) and OND 2026 against it | `processed/drivers/mjo_composites.csv`, `figures/drivers/mjo_rain_composites.png` |
| `scripts/15_walker.py` | Indian Ocean Walker circulation: equatorial omega and zonal wind sections, 500 hPa omega and 200 hPa divergence maps, ascent shift index and other indices with z scores, ranks and correlation with Kenya rainfall | `processed/drivers/walker_*`, `figures/drivers/walker_*.png` |
| `scripts/16_paper_figures.py` | Manuscript figures 1 to 4, each combining the panels of one step of the argument (rainfall, Indian Ocean SST, Walker circulation, MJO), 300 dpi | `figures/paper/fig0*.png` |
| `scripts/04_era5_daily.py` (or `jobs/era5_daily.sbatch`) | ERA5 GRIB to daily netCDF; rain on UTC days and on the KMD 06 EAT day | `processed/{circulation,moisture,rainfall}/era5_*_daily_*.nc` |
| `scripts/05_climatology.py` | Monthly and pentad rainfall statistics on the 0.25 deg grid (1991 to 2020, and 2001 to 2020 for all products), smoothed daily climatology of ERA5 fields | `processed/climatology/*.nc` |
| `scripts/06_station_vs_grid.py` | KMD against TAMSAT, IMERG, ERA5 (validation) and CHIRPS (consistency) at the 38 stations, daily and monthly, with a day offset check | `processed/verification/station_vs_grid_*.csv` |
| `scripts/07_maps_monthly.py` | Tercile and percent of normal maps, every product x month on one page (OND by default, `--months` for others), dry climate cells in grey, sea in pale blue; agreement map of the validation products | `figures/maps/rain_*.png` |
| `scripts/refresh.sh` | Reruns everything that has data; use after each download | all of the above |

As data arrives:  `git pull && source env.sh && bash scripts/refresh.sh`

Settings (domain, periods, ERA5 fields) are in `config/project.yml`.

## Data inventory

| Dataset | Folder | Period | Source | Script | Retrieved |
| --- | --- | --- | --- | --- | --- |
| KMD daily rain, Tmax, Tmin, 38 stations | raw/kmd | 2026-07-01 to 2026-12-08 | KMD daily forms, transcribed by hand | manual | 2026-12-08 |

## Processing decisions

- Station coordinates, elevations and climate zones come from the Kenya verification
  project station list (`configs/stations_synop.csv`, `configs/station_zones.csv`), so the
  Kenya subregions match that report.
- KMD rain on day D is the 24 h to 06 EAT on D. It is compared with CHIRPS day D-1 and with
  ERA5 `tp_kmd` (03 to 03 UTC, labelled by its end day).
- CHIRPS v3 `rnl` splits pentads into days using ERA5, so daily CHIRPS against ERA5 is
  cross-checked with the `sat` variant.

- Trace rainfall (TR) is stored as 0.0 mm with `rain_trace = 1`.
- A rain day is a day with at least 1.0 mm.
- Station rows relabelled by hand on the KMD forms are named as written:
  Kipevu to Kabete, Butere to Ngong, Kabarak to Kitui.
- 38 transcription readings are uncertain and carry a note in `qc_note`;
  none have been changed.
- Roles of the gridded products. Validation: TAMSAT v3.1, IMERG V07 Late, ERA5.
  Consistency only: CHIRPS v3, which blends Kenyan GTS station reports, so its agreement
  with KMD is partly by construction. CHIRPS v3 rnl also splits pentads into days with
  ERA5, so it is not independent of ERA5 at daily scale; main statistics are pentad and monthly.
- IMERG Late (no gauge correction) is used for every year, baseline and 2026, so all
  anomalies come from one algorithm. Final arrives about 3.5 months late.
- TAMSAT variable `rfe_filled` (estimates for every day).
- Day matching with KMD. The KMD records file the 24 h to 06 EAT under the previous
  day: KMD day D is 06 EAT on D to 06 EAT on D+1 (03 to 03 UTC). Found from the data on
  9 Dec 2026: CHIRPS and TAMSAT day D correlate with KMD day D at 0.44 and 0.34, against
  0.25 and 0.19 for day D-1. CHIRPS, IMERG (UTC days, 21 h overlap) and TAMSAT (day
  starts 06:15 UTC, 20.75 h overlap) are matched on the same date; ERA5 `tp_kmd`
  (03 to 03 UTC) is labelled by its start day. `station_vs_grid_lags.csv` checks this.
- Common grid 0.25 deg, centres at x.125. IMERG 0.1 deg is averaged by area (exact for
  these aligned grids); ERA5 grid points are interpolated to the centres.
- Baselines: 1991 to 2020 (CHIRPS, TAMSAT, ERA5) and 2001 to 2020 for all products,
  the only one for IMERG. Results are reported against both.

## Domain and periods

15°S to 20°N, 22°E to 52°E (contains both analysis boxes: 12°S to 15°N, 24°E to 52°E and 12°S to 18°N, 22°E to 52°E). Season 1 August to 31 December 2026, OND core.
Climatology 1991 to 2020.
