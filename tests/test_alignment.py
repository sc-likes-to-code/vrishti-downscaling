import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from alignment_study import era5_24h, imd_to_coarse

from vrishti import grids as g


def test_imd_to_coarse_constant_field():
    x = np.full((2, *g.TARGET_SHAPE), np.nan, dtype=np.float32)
    x[:, :129, :135] = 5.0
    c = imd_to_coarse(x)
    assert c.shape == (2, 31, 31)
    assert np.allclose(c[np.isfinite(c)], 5.0)
    # 1.5 deg box at 21N, 78E lies fully inside the IMD grid; 0N does not
    assert np.isfinite(c[0, np.searchsorted(g.COARSE_LAT, 21.0), np.searchsorted(g.COARSE_LON, 78.0)])
    assert np.isnan(c[0, 0, 0])


def test_imd_to_coarse_location():
    x = np.zeros((1, *g.TARGET_SHAPE), dtype=np.float32)
    i, j = np.searchsorted(g.TARGET_LAT, 21.0), np.searchsorted(g.TARGET_LON, 78.0)
    x[0, i, j] = 36.0  # one fine cell at the coarse centre
    c = imd_to_coarse(x)
    ci, cj = np.searchsorted(g.COARSE_LAT, 21.0), np.searchsorted(g.COARSE_LON, 78.0)
    assert np.unravel_index(np.nanargmax(c[0]), c[0].shape) == (ci, cj)


def test_era5_24h_window():
    t = pd.date_range("2000-05-30T00", "2000-06-03T18", freq="6h")
    vals = np.arange(len(t), dtype=float)[:, None, None] * np.ones((1, 2, 2))
    tp = xr.DataArray(vals, dims=("time", "y", "x"), coords={"time": t})
    days = pd.DatetimeIndex(["2000-06-01"])
    # window ending 06 UTC June 1 = steps at May31 12,18, Jun1 00,06
    idx = [list(t).index(pd.Timestamp(s)) for s in
           ["2000-05-31T12", "2000-05-31T18", "2000-06-01T00", "2000-06-01T06"]]
    assert era5_24h(tp, 6, 0, days)[0, 0, 0] == sum(idx)
