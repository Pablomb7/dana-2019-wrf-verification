"""Helpers to find and read WRF output files.

These replace the ``obtener_archivos`` / ``obtener_precip_acum`` functions that were copied
into most of the original scripts.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import numpy as np

_TIME = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2})[_:](\d{2})[_:](\d{2})")


def wrfout_time(filename: str | Path) -> datetime:
    """Valid time encoded in a WRF output file name (``wrfout_d02_2019-09-12_00_00_00``)."""
    m = _TIME.search(Path(filename).name)
    if not m:
        raise ValueError(f"no time stamp in {filename}")
    return datetime.strptime(
        f"{m.group(1)} {m.group(2)}:{m.group(3)}:{m.group(4)}", "%Y-%m-%d %H:%M:%S"
    )


def list_wrfout(folder: str | Path, domain: str = "d02") -> list[tuple[datetime, Path]]:
    """All output files of one domain, sorted by valid time."""
    files = [p for p in Path(folder).glob(f"wrfout_{domain}*") if _TIME.search(p.name)]
    return sorted(((wrfout_time(p), p) for p in files), key=lambda t: t[0])


def between(files: list[tuple[datetime, Path]], start: datetime, end: datetime):
    """Files whose valid time is within [start, end]."""
    return [(t, p) for t, p in files if start <= t <= end]


def accumulated_precip(rainc: np.ndarray, rainnc: np.ndarray) -> np.ndarray:
    """Total accumulated precipitation: convective (RAINC) plus grid-scale (RAINNC), in mm."""
    return np.asarray(rainc, float) + np.asarray(rainnc, float)


def precip_between(accum_start: np.ndarray, accum_end: np.ndarray) -> np.ndarray:
    """Precipitation fallen between two times from WRF's running accumulation.

    Small negative values from numerical noise are clipped to zero.
    """
    return np.clip(np.asarray(accum_end, float) - np.asarray(accum_start, float), 0, None)


def nearest_index(lats: np.ndarray, lons: np.ndarray, lat: float, lon: float) -> tuple[int, int]:
    """Grid indices (row, column) of the point closest to (lat, lon)."""
    d2 = (np.asarray(lats) - lat) ** 2 + (np.asarray(lons) - lon) ** 2
    return tuple(int(i) for i in np.unravel_index(np.argmin(d2), d2.shape))
