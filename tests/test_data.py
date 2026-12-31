"""Checks on the processed data and the D008 alignment. Skipped when data/ has not been built."""

import numpy as np
import pandas as pd
import pytest

from vrishti import DATA, data, grids

pytestmark = pytest.mark.skipif(not (DATA / "era5_jjas.zarr").exists(), reason="processed data not built")


def test_splits_and_mask():
    _, d_train = data.imd("train")
    _, d_val = data.imd("val")
    assert len(d_train) == 30 * 122 and len(d_val) == 5 * 122
    assert data.land_mask().sum() == 4964
    assert data.land_mask().shape == grids.TARGET_SHAPE


def test_era5_alignment_window():
    days = pd.DatetimeIndex(["1990-07-15"])
    steps = data.era5_steps(days)
    assert steps.shape == (1, 8, 4, 31, 31)
    daily = data.era5_daily_precip(days)
    # D008: daily precip is the sum of the four aligned 6-hour accumulations
    assert np.allclose(daily, steps[:, 0].sum(axis=1), atol=1e-4)
