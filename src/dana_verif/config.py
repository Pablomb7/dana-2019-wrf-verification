"""Data locations, read once from ``config.yaml`` (or environment variables).

Copy ``config.example.yaml`` to ``config.yaml`` and point it at your data. Environment
variables override the file: ``DANA_EXP_001``, ``DANA_EXP_002``, ``DANA_AEMET_DIR``,
``DANA_ROCIO_FILE``, ``DANA_STATIONS_DIR``.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
_FILE = Path(os.environ.get("DANA_CONFIG", ROOT / "config.yaml"))
_DEFAULTS = {
    "exp_001": "data/wrf/EXP_001",
    "exp_002": "data/wrf/EXP_002",
    "aemet_dir": "data/aemet",
    "rocio_file": "data/aemet/sfcan20190101a20191231_rot_mask.nc",
    "stations_dir": "data/aemet/estaciones",
}


def load(path: Path = _FILE) -> dict[str, Path]:
    values = dict(_DEFAULTS)
    if path.exists():
        values.update(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    for key in values:
        env = os.environ.get(f"DANA_{key.upper()}")
        if env:
            values[key] = env
    return {k: (Path(v) if Path(v).is_absolute() else ROOT / v) for k, v in values.items()}


_cfg = load()
EXP_001: Path = _cfg["exp_001"]  # standard sea-surface temperature (baseline)
EXP_002: Path = _cfg["exp_002"]  # high-resolution 5 km sea-surface temperature
AEMET_DIR: Path = _cfg["aemet_dir"]
ROCIO_FILE: Path = _cfg["rocio_file"]
STATIONS_DIR: Path = _cfg["stations_dir"]
