"""The OND season month by month, and El Nino years with the MJO, from gridded data only.

Three figures, written to figures/season/:

  season_evolution.png
      (a) accumulated Kenya rainfall from 1 October (CHIRPS v3; TAMSAT v3.1 for 2026 when
          on disk), 2026 against the 1991 to 2020 median and 10 to 90 percent range and the
          wet and dry analogue means
      (b) to (d) monthly values for October, November and December: Kenya rainfall anomaly,
          longitude of the anomalous 500 hPa ascent, 500 hPa omega over East Africa; each
          month shows the 1991 to 2020 interquartile range, the analogue years and 2026
      (e) daily RMM phase and amplitude in OND 2026
  el_nino_mjo_ond.png
      one row per El Nino year (OND Nino3.4 >= +0.5 K): daily Kenya rainfall anomaly
      (7 day running mean) over the MJO days that the composites mark as wet or dry for
      Kenya; rows ordered from the wettest to the driest season
  el_nino_indicators.png
      OND Kenya rainfall anomaly in El Nino years against indicators known before the
      season (September Nino3.4, DMI and IOD east pole) and against two that are only
      known during it (MJO wet minus dry days, position of the anomalous ascent)

Definitions
  El Nino year   mean Nino3.4 anomaly (ERA5, 1991 to 2020 base) over OND >= +0.5 K
  rainfall       Kenya land mean (box and mask of 14_mjo_composites.py), anomaly from the
                 smoothed 1991 to 2020 day-of-year mean; OND category from the terciles
                 of the 1991 to 2020 OND means
  MJO days       RMM amplitude >= 1; a phase is "wet" (or "dry") for Kenya when its OND
                 intraseasonal composite anomaly (CHIRPS, 14_mjo_composites.py) is positive (negative)
                 with p < 0.1. Balance = wet-phase days minus dry-phase days.
  2026           uses the days on disk; an incomplete season is marked in the outputs

Inputs: processed/drivers/ walker_indices.csv (15), indices_era5.csv (13), rmm_era5.csv (12),
        mjo_composites.csv (14); CHIRPS v3 and TAMSAT v3.1 daily files
Output: processed/season/ kenya_rain_daily.csv (cache, years before 2026),
        el_nino_years.csv, season_summary.txt; the three figures

Run:  source env.sh && python3 scripts/23_season_evolution.py [--rebuild-cache]
      The first run reads every CHIRPS year: submit it with sbatch --mem=32G.
"""

from __future__ import annotations

import argparse
import importlib.util

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

from ea_ond2026 import config

BASE = (1991, 2020)
WET = [1994, 1997, 2006, 2015, 2019, 2023]
DRY = [1991, 2002, 2009, 2018]
YEAR = 2026
EL_NINO_K = 0.5
P_PHASE = 0.1
SMOOTH_DAYS = 7
PA_S_TO_HPA_DAY = 864.0
MONTHS = {10: "Oct", 11: "Nov", 12: "Dec"}
CWET, CDRY, GREY = "#2166ac", "#bf812d", "0.65"
CMJO_WET, CMJO_DRY = "#c7e9c0", "#fdd0a2"


# ---------------------------------------------------------------- helpers

def load_script(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), config.REPO / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def letter(ax, i, x=-0.08, y=1.03):
    ax.text(x, y, f"({'abcdefgh'[i]})", transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="bottom", ha="right")


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path.name}")


def ond(index: pd.DatetimeIndex, year=None):
    m = index.month.isin(list(MONTHS))
    return m if year is None else m & (index.year == year)


# ---------------------------------------------------------------- data

def daily_rain(cfg, rebuild=False) -> dict[str, pd.DataFrame]:
    """Daily Kenya regional means, mm/day: {"CHIRPS v3": df, "TAMSAT v3.1": df (2026 only)}.
    Years before 2026 are cached; 2026 is read every run (final CHIRPS, then preliminary)."""
    mc = load_script("14_mjo_composites.py")
    out = config.path(cfg, "processed", "season")
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "kenya_rain_daily.csv"
    raw = lambda *p: config.path(cfg, "raw", *p)                       # noqa: E731
    land = xr.open_dataset(config.path(cfg, "processed", "climatology", "chirps_monthly_stats.nc"))[
        "mean"].sel(month=10, drop=True).notnull()
    files = mc.year_files(raw("chirps"), "chirps3_final_*_ea.nc")
    if cache.exists() and not rebuild:
        past = pd.read_csv(cache, index_col=0, parse_dates=True)
    else:
        past = mc.regional_series({y: f for y, f in files.items() if y < YEAR}, None, cfg["domain"], land)
        past.to_csv(cache, float_format="%.4f")
    parts = [past[past.index.year < YEAR]]
    if YEAR in files:
        parts.append(mc.regional_series({YEAR: files[YEAR]}, None, cfg["domain"], land))
    pre = sorted(raw("chirps").glob(f"chirps3_prelim_*_{YEAR}_ea.nc"))
    if pre:
        p = mc.regional_series({YEAR: pre[-1]}, None, cfg["domain"], land)
        have = pd.concat(parts).index
        parts.append(p[~p.index.isin(have)])
    chirps = pd.concat(parts).sort_index()
    chirps = chirps[~chirps.index.duplicated(keep="first")].dropna(how="all")
    rain = {"CHIRPS v3": chirps}
    tam = mc.year_files(raw("tamsat"), "tamsat31_p25_*_ea.nc")
    if YEAR in tam:
        rain["TAMSAT v3.1"] = mc.regional_series({YEAR: tam[YEAR]}, "precip", cfg["domain"], land).dropna(how="all")
    return rain


def mjo_phase_groups(cfg) -> tuple[set, set, str]:
    """Wet and dry MJO phases for Kenya from the CHIRPS OND composites."""
    f = config.path(cfg, "processed", "drivers", "mjo_composites.csv")
    if not f.exists():
        return set(), set(), "mjo_composites.csv missing: no phase groups"
    t = pd.read_csv(f)
    t = t[(t["product"] == "CHIRPS v3") & (t["region"] == "kenya") & t["phase"].str.startswith("P")]
    wet = {int(p[1:]) for p, a, pv in zip(t["phase"], t["anom_mm_day"], t["p_value"]) if a > 0 and pv < P_PHASE}
    dry = {int(p[1:]) for p, a, pv in zip(t["phase"], t["anom_mm_day"], t["p_value"]) if a < 0 and pv < P_PHASE}
    note = (f"MJO phases with a Kenya OND composite anomaly at p < {P_PHASE} (CHIRPS): "
            f"wet {sorted(wet) or 'none'}, dry {sorted(dry) or 'none'}")
    return wet, dry, note


def mjo_days(rmm: pd.DataFrame, wet: set, dry: set) -> pd.Series:
    """+1 on strong days of a wet phase, -1 on a dry phase, 0 otherwise."""
    strong = rmm["amplitude"] >= 1
    s = pd.Series(0, index=rmm.index)
    s[strong & rmm["phase"].isin(wet)] = 1
    s[strong & rmm["phase"].isin(dry)] = -1
    return s


def season_table(rain: pd.DataFrame, anom: pd.DataFrame, idx: pd.DataFrame, walker: pd.DataFrame,
                 mjo: pd.Series) -> pd.DataFrame:
    """One row per year: OND rainfall, its category and the indicators."""
    k = rain["kenya"]
    a = anom["kenya"]
    rows = {}
    for y in sorted(set(k.index.year)):
        sel = ond(k.index, y)
        n = int(k[sel].notna().sum())
        if n == 0:
            continue
        rows[y] = {"ond_days": n, "rain_mm_day": k[sel].mean(), "rain_anom_mm_day": a[ond(a.index, y)].mean()}
    t = pd.DataFrame.from_dict(rows, orient="index")
    clim = t.loc[BASE[0]:BASE[1], "rain_mm_day"].mean()
    t["rain_anom_pct"] = 100 * t["rain_anom_mm_day"] / clim
    lo, hi = t.loc[BASE[0]:BASE[1], "rain_anom_mm_day"].quantile([1 / 3, 2 / 3])
    t["category"] = np.where(t["rain_anom_mm_day"] > hi, "wet",
                             np.where(t["rain_anom_mm_day"] < lo, "dry", "normal"))
    t["complete"] = t["ond_days"] >= 92

    for c in ("nino34", "dmi", "iod_east", "iod_west"):
        sep = idx[idx.index.month == 9][c]
        t[f"{c}_sep"] = t.index.map(dict(zip(sep.index.year, sep)))
    o = idx[idx.index.month.isin(list(MONTHS))]
    cnt = o.groupby(o.index.year)["nino34"].count()
    t["nino34_ond"] = t.index.map(o.groupby(o.index.year)["nino34"].mean())
    t["nino34_ond_months"] = t.index.map(cnt).fillna(0).astype(int)

    w = walker.copy()
    w["month"] = w["month"].astype(str)
    for key, col in (("OND", "ascent_anom_lon_ond"), ("ON", "ascent_anom_lon_on")):
        s = w[w["month"] == key].set_index("year")["ascent_anom_lon"]
        t[col] = t.index.map(s)
    t["ascent_anom_lon"] = t["ascent_anom_lon_ond"].fillna(t["ascent_anom_lon_on"])
    t["ascent_months"] = np.where(t["ascent_anom_lon_ond"].notna(), "OND",
                                  np.where(t["ascent_anom_lon_on"].notna(), "ON", ""))

    m = mjo[ond(mjo.index)]
    t["mjo_wet_days"] = t.index.map((m == 1).groupby(m.index.year).sum())
    t["mjo_dry_days"] = t.index.map((m == -1).groupby(m.index.year).sum())
    t["mjo_balance"] = t["mjo_wet_days"] - t["mjo_dry_days"]
    t["el_nino"] = t["nino34_ond"] >= EL_NINO_K
    t.index.name = "year"
    return t


def cumulative(k: pd.Series, y: int) -> pd.Series:
    """Accumulated rainfall (mm) from 1 October, indexed by day of OND (1 to 92)."""
    s = k[ond(k.index, y)]
    c = s.cumsum()
    c.index = (s.index - pd.Timestamp(y, 10, 1)).days + 1
    return c


# ---------------------------------------------------------------- figures

def fig_evolution(rain: dict, anom: pd.DataFrame, walker: pd.DataFrame, rmm: pd.DataFrame, outfile):
    k = rain["CHIRPS v3"]["kenya"]
    fig = plt.figure(figsize=(11, 8.2))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.25, 1, 0.55], hspace=0.75, wspace=0.32)

    # (a) accumulated rainfall
    ax = fig.add_subplot(gs[0, :])
    base = pd.DataFrame({y: cumulative(k, y) for y in range(BASE[0], BASE[1] + 1)})
    d = base.index
    ax.fill_between(d, base.quantile(0.1, axis=1), base.quantile(0.9, axis=1), color=GREY, alpha=0.3,
                    lw=0, label="1991 to 2020, 10 to 90 %")
    ax.plot(d, base.median(axis=1), color="0.35", lw=1.2, label="1991 to 2020 median")
    for yrs, col, lab in ((WET, CWET, "wet analogues, mean"), (DRY, CDRY, "dry analogues, mean")):
        ax.plot(d, pd.DataFrame({y: cumulative(k, y) for y in yrs}).mean(axis=1), color=col, lw=1.3, label=lab)
    c26 = cumulative(k, YEAR)
    ax.plot(c26.index, c26, color="k", lw=2, label=f"{YEAR}, CHIRPS v3")
    if "TAMSAT v3.1" in rain:
        t26 = cumulative(rain["TAMSAT v3.1"]["kenya"], YEAR)
        ax.plot(t26.index, t26, color="k", lw=1.2, ls="--", label=f"{YEAR}, TAMSAT v3.1")
    for day in (32, 62):
        ax.axvline(day, color="0.85", lw=0.8, zorder=0)
    ax.set_xticks([1, 32, 62, 92], ["1 Oct", "1 Nov", "1 Dec", "31 Dec"])
    ax.set_xlim(1, 92)
    ax.set_ylim(0, None)
    ax.set_ylabel("accumulated rainfall (mm)")
    ax.set_title("Accumulated Kenya rainfall from 1 October", fontsize=10)
    ax.legend(fontsize=7, ncol=2, frameon=False, loc="upper left")
    letter(ax, 0, x=-0.035)

    # (b) to (d) monthly values
    w = walker.copy()
    w["month"] = w["month"].astype(str)
    mon = anom["kenya"][ond(anom.index)]
    mon = mon.groupby([mon.index.year, mon.index.month]).agg(["mean", "count"])
    panels = [
        ("Kenya rainfall anomaly", "mm/day",
         lambda y, m: mon["mean"].get((y, m), np.nan) if mon["count"].get((y, m), 0) >= 28 else np.nan),
        ("Longitude of anomalous 500 hPa ascent", "degrees east",
         lambda y, m: _w(w, y, m, "ascent_anom_lon", 1.0)),
        ("500 hPa omega anomaly, 5S to 5N, 35 to 50E", "hPa/day",
         lambda y, m: _w(w, y, m, "omega500_ea", PA_S_TO_HPA_DAY) - _wclim(w, m, "omega500_ea", PA_S_TO_HPA_DAY)),
    ]
    rng = np.random.default_rng(1)
    for i, (title, unit, get) in enumerate(panels):
        ax = fig.add_subplot(gs[1, i])
        for j, m in enumerate(MONTHS):
            b = np.array([get(y, m) for y in range(BASE[0], BASE[1] + 1)], dtype=float)
            b = b[np.isfinite(b)]
            if b.size:
                q1, q3 = np.percentile(b, [25, 75])
                ax.add_patch(plt.Rectangle((j - 0.3, q1), 0.6, q3 - q1, color=GREY, alpha=0.35, lw=0))
                ax.plot([j - 0.3, j + 0.3], [np.median(b)] * 2, color="0.35", lw=1)
            for yrs, col, off in ((WET, CWET, -0.12), (DRY, CDRY, 0.12)):
                v = np.array([get(y, m) for y in yrs], dtype=float)
                ax.scatter(j + off + rng.uniform(-0.04, 0.04, v.size), v, s=14, color=col, zorder=3,
                           edgecolor="none")
            v26 = get(YEAR, m)
            if np.isfinite(v26):
                ax.scatter(j, v26, marker="*", s=110, color="k", zorder=4)
            else:
                ax.text(j, 0.03, "not yet", transform=ax.get_xaxis_transform(), ha="center", fontsize=7,
                        color="0.4")
        if i != 1:
            ax.axhline(0, color="0.5", lw=0.6)
        if i == 2:
            ax.text(0.02, 0.97, "positive is sinking", transform=ax.transAxes, fontsize=7, va="top", color="0.4")
        ax.set_xticks(range(len(MONTHS)), list(MONTHS.values()))
        ax.set_xlim(-0.6, len(MONTHS) - 0.4)
        ax.set_ylabel(unit)
        ax.set_title(title, fontsize=9)
        letter(ax, i + 1)
    handles = [Patch(color=GREY, alpha=0.35, label="1991 to 2020, interquartile range"),
               Line2D([], [], color="0.35", label="1991 to 2020 median"),
               Line2D([], [], marker="o", ls="", color=CWET, label="wet analogue years"),
               Line2D([], [], marker="o", ls="", color=CDRY, label="dry analogue years"),
               Line2D([], [], marker="*", ls="", ms=10, color="k", label=str(YEAR))]
    y0 = ax.get_position().y0
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y0 - 0.035), ncol=5, fontsize=7,
               frameon=False)

    # (e) MJO in OND 2026
    ax = fig.add_subplot(gs[2, :])
    r = rmm[ond(rmm.index, YEAR)]
    if len(r):
        day = (r.index - pd.Timestamp(YEAR, 10, 1)).days + 1
        cmap = ListedColormap(plt.get_cmap("tab10").colors[:8])
        strong = r["amplitude"] >= 1
        ax.bar(day[strong], r["amplitude"][strong], width=1, color=cmap((r["phase"][strong] - 1) / 7.999))
        ax.bar(day[~strong], r["amplitude"][~strong], width=1, color="0.85")
        ax.axhline(1, color="0.4", lw=0.6, ls=":")
        ax.legend(handles=[Patch(color=cmap(p / 7.999), label=f"phase {p + 1}") for p in range(8)] +
                  [Patch(color="0.85", label="amplitude < 1")],
                  fontsize=6.5, ncol=9, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    ax.set_xlim(1, 92)
    ax.set_ylabel("RMM amplitude")
    ax.set_title(f"MJO phase and amplitude, OND {YEAR}", fontsize=9)
    ax.set_xticks([1, 32, 62], ["1 Oct", "1 Nov", "1 Dec"])
    letter(ax, 4, x=-0.06)
    save(fig, outfile)


def _wclim(w, m, col, f):
    s = w[(w["month"] == str(m)) & (w["year"] >= BASE[0]) & (w["year"] <= BASE[1])][col]
    return float(s.mean()) * f


def _w(w, y, m, col, f):
    s = w[(w["year"] == y) & (w["month"] == str(m))][col]
    return float(s.iloc[0]) * f if len(s) and pd.notna(s.iloc[0]) else np.nan


def fig_el_nino_rows(tab: pd.DataFrame, anom: pd.DataFrame, mjo: pd.Series, wet: set, dry: set, outfile):
    t = tab[tab["el_nino"]].sort_values("rain_anom_mm_day", ascending=False)
    a = anom["kenya"].rolling(SMOOTH_DAYS, center=True, min_periods=SMOOTH_DAYS // 2 + 1).mean()
    n = len(t)
    fig, axes = plt.subplots(n, 1, figsize=(8.5, 0.62 * n + 1.2), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    lim = np.nanpercentile(np.abs(a[ond(a.index)]), 99)
    for ax, (y, row) in zip(axes, t.iterrows()):
        s = a[ond(a.index, y)]
        d = (s.index - pd.Timestamp(y, 10, 1)).days + 1
        m = mjo[ond(mjo.index, y)]
        md = (m.index - pd.Timestamp(y, 10, 1)).days + 1
        for val, col in ((1, CMJO_WET), (-1, CMJO_DRY)):
            for x in md[m.values == val]:
                ax.axvspan(x - 0.5, x + 0.5, color=col, lw=0, zorder=0)
        ax.fill_between(d, 0, s, where=s >= 0, color=CWET, lw=0, interpolate=True)
        ax.fill_between(d, 0, s, where=s < 0, color=CDRY, lw=0, interpolate=True)
        ax.axhline(0, color="0.3", lw=0.5)
        ax.set_ylim(-lim, lim)
        ax.set_yticks([])
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        flag = "" if row["complete"] else " (incomplete)"
        ax.text(-0.01, 0.5, f"{y}", transform=ax.transAxes, ha="right", va="center", fontsize=8,
                fontweight="bold" if y == YEAR else "normal")
        ax.text(1.01, 0.5, f"{row['rain_anom_pct']:+.0f}%{flag}  Nino3.4 {row['nino34_ond']:+.1f}  "
                f"DMI {row['dmi_sep']:+.1f}", transform=ax.transAxes, ha="left", va="center", fontsize=7)
    axes[-1].set_xticks([1, 32, 62, 92], ["1 Oct", "1 Nov", "1 Dec", "31 Dec"])
    axes[-1].set_xlim(1, 92)
    axes[0].set_title(f"Kenya daily rainfall anomaly ({SMOOTH_DAYS} day running mean) and MJO days, "
                      "OND of El Nino years", fontsize=9, pad=22)
    axes[0].text(1.01, 1.25, "OND anomaly, OND Nino3.4 (K), September DMI (K)",
                 transform=axes[0].transAxes, fontsize=6.5, color="0.35")
    fig.legend(handles=[Patch(color=CWET, label="rainfall above normal"),
                        Patch(color=CDRY, label="rainfall below normal"),
                        Patch(color=CMJO_WET, label=f"MJO wet phase for Kenya {sorted(wet)}"),
                        Patch(color=CMJO_DRY, label=f"MJO dry phase for Kenya {sorted(dry)}")],
               loc="lower center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(hspace=0.15, bottom=0.45 / (0.62 * n + 1.2) + 0.02, left=0.08, right=0.72)
    save(fig, outfile)


INDICATORS = [   # column, axis label, known before the season
    ("nino34_sep", "Nino3.4, September (K)", True),
    ("dmi_sep", "DMI, September (K)", True),
    ("iod_east_sep", "IOD east pole SST, September (K)", True),
    ("mjo_balance", "MJO wet minus dry phase days, OND", False),
    ("ascent_anom_lon", "longitude of anomalous ascent (degrees east)", False),
]


def fig_indicators(tab: pd.DataFrame, outfile) -> list[str]:
    t = tab[tab["el_nino"]]
    past = t[t.index != YEAR]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6))
    lines = []
    cat_col = {"wet": CWET, "dry": CDRY, "normal": "0.5"}
    for i, (ax, (col, lab, before)) in enumerate(zip(axes.flat, INDICATORS)):
        ok = past[[col, "rain_anom_pct"]].dropna()
        ax.scatter(ok[col], ok["rain_anom_pct"], c=[cat_col[c] for c in past.loc[ok.index, "category"]],
                   s=28, zorder=3, edgecolor="none")
        for y, r in ok.iterrows():
            ax.annotate(str(y)[2:], (r[col], r["rain_anom_pct"]), fontsize=6, xytext=(3, 2),
                        textcoords="offset points", color="0.3")
        if YEAR in t.index and pd.notna(t.loc[YEAR, col]):
            ax.scatter(t.loc[YEAR, col], t.loc[YEAR, "rain_anom_pct"], marker="*", s=130, color="k", zorder=4)
        ax.axhline(0, color="0.5", lw=0.6)
        sub = "known before the season" if before else "known only during the season"
        if len(ok) >= 5:
            rho, p = stats.spearmanr(ok[col], ok["rain_anom_pct"])
            sub += f"\nSpearman r = {rho:.2f} (p = {p:.2f}), n = {len(ok)}"
            lines.append(f"  {col:16s} {'before' if before else 'during'} the season: "
                         f"Spearman r {rho:+.2f}, p {p:.3f}, n {len(ok)}")
        ax.set_xlabel(lab, fontsize=8)
        ax.set_ylabel("OND Kenya rainfall anomaly (%)" if i % 3 == 0 else "")
        ax.set_title(sub, fontsize=8, color="0.3")
        letter(ax, i)
    ax = axes.flat[-1]
    ax.axis("off")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=CWET, label="wet season (upper tercile)"),
                       Line2D([], [], marker="o", ls="", color="0.5", label="near normal"),
                       Line2D([], [], marker="o", ls="", color=CDRY, label="dry season (lower tercile)"),
                       Line2D([], [], marker="*", ls="", ms=11, color="k", label=str(YEAR))],
              loc="center", frameon=False, fontsize=8, title="El Nino years", title_fontsize=8)
    fig.suptitle("OND Kenya rainfall anomaly in El Nino years against ocean and atmosphere indicators",
                 fontsize=10)
    fig.tight_layout()
    save(fig, outfile)
    return lines


# ---------------------------------------------------------------- main

def main() -> None:
    cfg = config.load()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rebuild-cache", action="store_true", help="read every CHIRPS year again")
    args = ap.parse_args()
    drv = config.path(cfg, "processed", "drivers")
    need = {k: drv / f for k, f in (("walker", "walker_indices.csv"), ("idx", "indices_era5.csv"),
                                     ("rmm", "rmm_era5.csv"))}
    missing = [f.name for f in need.values() if not f.exists()]
    if missing:
        print("Missing inputs:", ", ".join(missing))
        return
    walker = pd.read_csv(need["walker"])
    idx = pd.read_csv(need["idx"], index_col=0, parse_dates=True)
    rmm = pd.read_csv(need["rmm"], index_col=0, parse_dates=True)
    rain = daily_rain(cfg, args.rebuild_cache)
    run(cfg, rain, walker, idx, rmm)


def run(cfg, rain, walker, idx, rmm):
    mc = load_script("14_mjo_composites.py")
    chirps = rain["CHIRPS v3"]
    anom, _ = mc.anomalies(chirps, BASE)
    wet, dry, note = mjo_phase_groups(cfg)
    mjo = mjo_days(rmm, wet, dry)
    tab = season_table(chirps, anom, idx, walker, mjo)

    out = config.path(cfg, "processed", "season")
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "el_nino_years.csv", float_format="%.3f")
    figs = config.path(cfg, "figures", "season")
    fig_evolution(rain, anom, walker, rmm, figs / "season_evolution.png")
    fig_el_nino_rows(tab, anom, mjo, wet, dry, figs / "el_nino_mjo_ond.png")
    corr = fig_indicators(tab, figs / "el_nino_indicators.png")
    rmm = rmm.copy()

    last = chirps["kenya"].dropna().index.max()
    lines = [f"OND season, Kenya (CHIRPS v3), anomalies from {BASE[0]} to {BASE[1]}",
             f"last CHIRPS day on disk: {last:%Y-%m-%d}", note, ""]
    if YEAR in tab.index:
        r = tab.loc[YEAR]
        lines.append(f"{YEAR}: {int(r['ond_days'])} of 92 OND days, mean anomaly {r['rain_anom_mm_day']:+.2f} "
                     f"mm/day ({r['rain_anom_pct']:+.0f}%), category so far {r['category']}")
        k = chirps["kenya"]
        for m, name in MONTHS.items():
            s = anom["kenya"][(anom.index.year == YEAR) & (anom.index.month == m)]
            if len(s):
                past = [anom["kenya"][(anom.index.year == y) & (anom.index.month == m)].mean()
                        for y in range(BASE[0], BASE[1] + 1)]
                rank = int(np.sum(np.array(past) < s.mean())) + 1
                lines.append(f"  {name}: {len(s)} days, anomaly {s.mean():+.2f} mm/day, "
                             f"rank {rank} of {len(past) + 1} from driest (1991 to 2020 and {YEAR})")
        c = cumulative(k, YEAR)
        base = pd.DataFrame({y: cumulative(k, y) for y in range(BASE[0], BASE[1] + 1)})
        dlast = int(c.index.max())
        lines.append(f"  accumulated to day {dlast}: {c.iloc[-1]:.0f} mm against a median of "
                     f"{base.loc[dlast].median():.0f} mm; {int((base.loc[dlast] < c.iloc[-1]).sum())} of "
                     f"{base.shape[1]} base years were lower")
        if "TAMSAT v3.1" in rain:
            tc = cumulative(rain["TAMSAT v3.1"]["kenya"], YEAR)
            lines.append(f"  TAMSAT v3.1 accumulated to day {int(tc.index.max())}: {tc.iloc[-1]:.0f} mm")
    lines += ["", f"{YEAR} by region: mean anomaly in mm/day (percent of the 1991 to 2020 mean), "
              "rank from driest among 1991 to 2020 and " + str(YEAR)]
    mc = load_script("14_mjo_composites.py")
    for reg, (*_, label) in mc.REGIONS.items():
        if reg not in chirps:
            continue
        parts = []
        for key, months in [(MONTHS[m], [m]) for m in MONTHS] + [("OND so far", list(MONTHS))]:
            sel = (anom.index.year == YEAR) & anom.index.month.isin(months)
            n = int(anom.loc[sel, reg].notna().sum())
            if n == 0:
                continue
            doy = anom.index.dayofyear
            last = doy[sel].max()
            v = anom.loc[sel, reg].mean()
            ra = chirps[reg].reindex(anom.index)
            clim = ra[(anom.index.year >= BASE[0]) & (anom.index.year <= BASE[1]) &
                      anom.index.month.isin(months) & (doy <= last)].mean()
            past = [anom[reg][(anom.index.year == y) & anom.index.month.isin(months) & (doy <= last)].mean()
                    for y in range(BASE[0], BASE[1] + 1)]
            rank = int(np.sum(np.array(past) < v)) + 1
            parts.append(f"{key} {v:+.2f} ({100 * v / clim:+.0f}%) r{rank}")
        lines.append(f"  {label:22s} " + "; ".join(parts))
    wv = walker.copy()
    wv["month"] = wv["month"].astype(str)
    lines += ["", f"{YEAR} circulation against 1991 to 2020 (median, interquartile range) and the wet analogue mean:"]
    for col, name, f in (("ascent_anom_lon", "anomalous ascent centre (deg E)", 1.0),
                         ("omega500_ea", "500 hPa omega, 5S to 5N, 35 to 50E (hPa/day)", PA_S_TO_HPA_DAY)):
        for m, mname in MONTHS.items():
            b = np.array([_w(wv, y, m, col, f) for y in range(BASE[0], BASE[1] + 1)])
            b = b[np.isfinite(b)]
            v = _w(wv, YEAR, m, col, f)
            wet = np.nanmean([_w(wv, y, m, col, f) for y in WET])
            if b.size:
                q1, med, q3 = np.percentile(b, [25, 50, 75])
                lines.append(f"  {name}, {mname}: {YEAR} {v:.1f}; median {med:.1f} ({q1:.1f} to {q3:.1f}); "
                             f"wet years {wet:.1f}")
    phase = rmm[ond(rmm.index) & (rmm["amplitude"] >= 1)]["phase"]
    past_ph = phase[(phase.index.year >= BASE[0]) & (phase.index.year <= BASE[1])]
    lines += ["", "Share of strong MJO days in each phase, OND 1991 to 2020 (check: about 12.5% each):",
              "  " + ", ".join(f"P{int(p)} {100 * c:.0f}%" for p, c in
                              past_ph.value_counts(normalize=True).sort_index().items())]
    en = tab[tab["el_nino"]]
    lines += ["", f"El Nino years (OND Nino3.4 >= {EL_NINO_K} K): {len(en)}",
              en[["rain_anom_pct", "category", "nino34_ond", "nino34_sep", "dmi_sep", "iod_east_sep",
                  "mjo_wet_days", "mjo_dry_days", "mjo_balance", "ascent_anom_lon", "ascent_months"]]
              .round(2).to_string(),
              "", "Rank correlation with OND Kenya rainfall, El Nino years before 2026:"] + corr
    text = "\n".join(lines)
    (out / "season_summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
