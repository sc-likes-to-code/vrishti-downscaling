import numpy as np

from vrishti import grids as g


def test_shapes():
    assert g.TARGET_SHAPE == (136, 136)
    assert g.COARSE_SHAPE == (31, 31)
    assert g.IMD_SHAPE == (129, 135)


def test_ascending_and_steps():
    for ax, step in [(g.TARGET_LAT, 0.25), (g.TARGET_LON, 0.25), (g.COARSE_LAT, 1.5), (g.COARSE_LON, 1.5)]:
        assert np.allclose(np.diff(ax), step)


def test_imd_is_subgrid_of_target():
    assert g.IMD_ROW0 == 0 and g.IMD_COL0 == 0
    assert np.allclose(g.TARGET_LAT[: g.IMD_SHAPE[0]], g.IMD_LAT)
    assert np.allclose(g.TARGET_LON[: g.IMD_SHAPE[1]], g.IMD_LON)
    # padding: 7 rows north, 1 column east
    assert g.TARGET_SHAPE[0] - g.IMD_SHAPE[0] == 7
    assert g.TARGET_SHAPE[1] - g.IMD_SHAPE[1] == 1


def test_fine_grid_on_quarter_degree_multiples():
    # ERA5 0.25 deg static grid lines up exactly: every coordinate is a multiple of 0.25
    for ax in (g.TARGET_LAT, g.TARGET_LON):
        assert np.allclose(ax / 0.25, np.round(ax / 0.25))


def test_coarse_box_contains_target_box():
    assert g.COARSE_LAT[0] <= g.TARGET_LAT[0] and g.COARSE_LAT[-1] >= g.TARGET_LAT[-1]
    assert g.COARSE_LON[0] <= g.TARGET_LON[0] and g.COARSE_LON[-1] >= g.TARGET_LON[-1]


def test_pad_roundtrip():
    x = np.random.default_rng(0).random((3, *g.IMD_SHAPE)).astype(np.float32)
    p = g.pad_imd_to_target(x)
    assert p.shape == (3, 136, 136)
    assert np.array_equal(p[:, :129, :135], x)
    assert np.isnan(p[:, 129:, :]).all() and np.isnan(p[:, :, 135:]).all()
