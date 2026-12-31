import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fresh_test import bootstrap_ci

from vrishti.arco import W_LAT, W_LON


def test_area_weights_preserve_constants_and_linear_longitude():
    assert np.allclose(W_LAT.sum(1), 1) and np.allclose(W_LON.sum(1), 1)
    lon = np.arange(50, 112.1, 0.25)
    assert np.allclose(W_LON @ lon, np.arange(58.5, 103.6, 1.5))


def test_bootstrap_interval_covers_a_clear_difference():
    d = np.random.default_rng(1).normal(-1, 0.5, 366)
    lo, hi = bootstrap_ci(d)
    assert lo < d.mean() < hi < 0
