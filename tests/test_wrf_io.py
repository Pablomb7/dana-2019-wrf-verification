from datetime import datetime

import numpy as np

from dana_verif.wrf_io import (
    accumulated_precip,
    between,
    list_wrfout,
    nearest_index,
    precip_between,
    wrfout_time,
)


def test_wrfout_time():
    assert wrfout_time("wrfout_d02_2019-09-12_06_00_00") == datetime(2019, 9, 12, 6)
    assert wrfout_time("wrfout_d02_2019-09-12_06:00:00") == datetime(2019, 9, 12, 6)


def test_list_and_filter(tmp_path):
    for h in (0, 6, 12, 18):
        (tmp_path / f"wrfout_d02_2019-09-12_{h:02d}_00_00").touch()
    (tmp_path / "wrfout_d01_2019-09-12_00_00_00").touch()
    files = list_wrfout(tmp_path, "d02")
    assert len(files) == 4 and files[0][0].hour == 0
    sel = between(files, datetime(2019, 9, 12, 6), datetime(2019, 9, 12, 12))
    assert [t.hour for t, _ in sel] == [6, 12]


def test_precip_helpers():
    total = accumulated_precip(np.array([1.0, 2.0]), np.array([0.5, 0.0]))
    assert list(total) == [1.5, 2.0]
    assert list(precip_between(np.array([5.0, 3.0]), np.array([7.0, 2.999]))) == [2.0, 0.0]


def test_nearest_index():
    lat, lon = np.meshgrid(np.arange(37, 39.01, 0.5), np.arange(-2, 0.01, 0.5), indexing="ij")
    assert nearest_index(lat, lon, 38.1, -0.9) == (2, 2)
