# East Africa OND 2026 rainfall study

Evolution, drivers and ECMWF predictability of the October to December 2026
short rains over East Africa, with Kenya as the detailed case study.
Philip Koboko and Bohn.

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
| `scripts/04_era5_daily.py` (or `jobs/era5_daily.sbatch`) | ERA5 GRIB to daily netCDF; rain on UTC days and on the KMD 06 EAT day | `processed/{circulation,moisture,rainfall}/era5_*_daily_*.nc` |
| `scripts/05_climatology.py` | 1991 to 2020 monthly and pentad rainfall statistics, smoothed daily climatology of ERA5 fields | `processed/climatology/*.nc` |
| `scripts/06_station_vs_grid.py` | KMD against CHIRPS and ERA5 at the 38 stations, daily and monthly | `processed/verification/station_vs_grid_*.csv` |
| `scripts/07_maps_monthly.py` | Percent of normal and tercile maps for each complete 2026 month | `figures/maps/*.png` |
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

## Domain and periods

15°S to 20°N, 25°E to 52°E. Season 1 August to 31 December 2026, OND core.
Climatology 1991 to 2020.
