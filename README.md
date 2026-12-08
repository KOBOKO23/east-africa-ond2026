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
| `scripts/01_kmd_summary.py` | KMD monthly and OND totals, QC report | `processed/rainfall/kmd_*.csv` |
| `scripts/02_era5_requests.py` | Writes MARS request files for ERA5, 1991 to 2026, Aug to Dec | `work/mars/requests/*.req` |
| `jobs/era5_get.sbatch` | Runs the MARS requests as a Slurm array | `raw/era5/{pl,sl,tp}/*.grib` |
| `scripts/03_get_chirps.py` | Downloads CHIRPS v3 daily (final, or prelim for recent weeks), cuts to domain | `raw/chirps/*.nc` |

Settings (domain, periods, ERA5 fields) are in `config/project.yml`.

## Data inventory

| Dataset | Folder | Period | Source | Script | Retrieved |
| --- | --- | --- | --- | --- | --- |
| KMD daily rain, Tmax, Tmin, 38 stations | raw/kmd | 2026-07-01 to 2026-12-08 | KMD daily forms, transcribed by hand | manual | 2026-12-08 |

## Processing decisions

- Trace rainfall (TR) is stored as 0.0 mm with `rain_trace = 1`.
- A rain day is a day with at least 1.0 mm.
- Station rows relabelled by hand on the KMD forms are named as written:
  Kipevu to Kabete, Butere to Ngong, Kabarak to Kitui.
- 38 transcription readings are uncertain and carry a note in `qc_note`;
  none have been changed.

## Domain and periods

15°S to 20°N, 25°E to 52°E. Season 1 August to 31 December 2026, OND core.
Climatology 1991 to 2020.
