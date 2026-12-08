"""Read config/project.yml, expanding ${ENV_VARS} in path strings."""

from __future__ import annotations

import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG_FILE = REPO / "config" / "project.yml"


def covers(ds, domain: dict, tol: float = 0.3) -> bool:
    """True when a dataset's grid reaches every edge of the domain (within tol degrees)."""
    lat = "latitude" if "latitude" in ds.coords else "lat"
    lon = "longitude" if "longitude" in ds.coords else "lon"
    la, lo = ds[lat].values, ds[lon].values
    return (la.min() <= domain["south"] + tol and la.max() >= domain["north"] - tol and
            lo.min() <= domain["west"] + tol and lo.max() >= domain["east"] - tol)


def _expand(value):
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def load(path: Path | str = CONFIG_FILE) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg = _expand(cfg)
    for key, val in cfg["paths"].items():
        if "${" in str(val):
            raise RuntimeError(f"paths.{key} still has an unset variable: {val}. Run 'source env.sh'.")
    return cfg


def path(cfg: dict, key: str, *parts: str) -> Path:
    """Absolute path under one of the configured roots, e.g. path(cfg, 'raw', 'kmd')."""
    root = Path(cfg["paths"][key])
    if not root.is_absolute():
        root = REPO / root
    return root.joinpath(*parts)


def mars_area(cfg: dict) -> str:
    """Domain as a MARS area string: north/west/south/east."""
    d = cfg["domain"]
    return f"{d['north']}/{d['west']}/{d['south']}/{d['east']}"
