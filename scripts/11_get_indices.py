"""Download published climate indices for the drivers analysis.

  rmm      : MJO Real-time Multivariate index (RMM1, RMM2, phase, amplitude), daily,
             Bureau of Meteorology (Wheeler and Hendon 2004)
  nino34   : Nino3.4 SST and anomaly from ERSSTv5, monthly, 1991 to 2020 base, NOAA CPC
  dmi      : Dipole Mode Index from HadISST1.1, monthly, NOAA PSL

Raw text files are kept unchanged in $EA_DATA/raw/indices/ with the date of download, so
the exact version used in the paper can be cited. Our own Nino3.4 and IOD pole indices
from ERA5 SST (group sstm in 02_era5_requests.py) are computed separately and compared
with these published ones.

Run:  source env.sh && python3 scripts/11_get_indices.py
"""

from __future__ import annotations

import datetime as dt
import urllib.request

from ea_ond2026 import config

SOURCES = {
    "rmm": "http://www.bom.gov.au/climate/mjo/graphics/rmm.74toRealtime.txt",
    "nino34": "https://www.cpc.ncep.noaa.gov/data/indices/ersst5.nino.mth.91-20.ascii",
    "dmi": "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data",
}


def main() -> None:
    cfg = config.load()
    out = config.path(cfg, "raw", "indices")
    out.mkdir(parents=True, exist_ok=True)
    today = dt.date.today()
    for name, url in SOURCES.items():
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research download)"})
            with urllib.request.urlopen(req, timeout=120) as r:
                text = r.read().decode("utf-8", "replace")
        except Exception as exc:  # noqa: BLE001
            print(f"{name}: FAILED ({exc}) {url}")
            continue
        target = out / f"{name}_{today:%Y%m%d}.txt"
        target.write_text(text)
        lines = [l for l in text.splitlines() if l.strip()]
        print(f"{name}: {target.name}, {len(lines)} lines; last: {lines[-1][:90]}")


if __name__ == "__main__":
    main()
