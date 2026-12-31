"""Metric correctness on small synthetic cases. Uses CUDA when available, else CPU (tiny arrays only)."""

import math

import numpy as np
import pytest
import torch

from vrishti.eval import metrics as M
from vrishti.eval.baselines import _interp_rows, _sorted_quantiles

DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def gaussian_crps(mu, sigma, y):
    z = (y - mu) / sigma
    phi = math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    Phi = 0.5 * (1 + math.erf(z / math.sqrt(2)))
    return sigma * (z * (2 * Phi - 1) + 2 * phi - 1 / math.sqrt(math.pi))


def test_crps_matches_gaussian_closed_form():
    g = torch.Generator(device=DEV).manual_seed(0)
    m, c = 4000, 50
    fl = torch.randn((1, m, c), generator=g, device=DEV, dtype=torch.float64)
    for y in (0.0, 0.7, -1.5):
        yl = torch.full((1, c), y, device=DEV, dtype=torch.float64)
        got = M.crps_ensemble(fl, yl).mean().item()
        assert got == pytest.approx(gaussian_crps(0.0, 1.0, y), abs=0.01)


def test_crps_sorted_identity_equals_bruteforce():
    g = torch.Generator(device=DEV).manual_seed(1)
    fl = torch.rand((3, 7, 5), generator=g, device=DEV, dtype=torch.float64)
    yl = torch.rand((3, 5), generator=g, device=DEV, dtype=torch.float64)
    m = fl.shape[1]
    t1 = (fl - yl[:, None]).abs().mean(1)
    t2 = (fl[:, :, None] - fl[:, None]).abs().sum(dim=(1, 2)) / (2 * m * (m - 1))
    assert torch.allclose(M.crps_ensemble(fl, yl), t1 - t2)


def test_crps_single_member_is_mae():
    fl = torch.tensor([[[1.0, 4.0]]], device=DEV)
    yl = torch.tensor([[2.0, 2.0]], device=DEV)
    assert torch.allclose(M.crps_ensemble(fl, yl), torch.tensor([[1.0, 2.0]], device=DEV))


def test_calibrated_ensemble_spread_skill_and_rank_hist():
    g = torch.Generator(device=DEV).manual_seed(2)
    t, m, c = 200, 10, 300
    truth_and_members = torch.randn((t, m + 1, c), generator=g, device=DEV)
    fl, yl = truth_and_members[:, 1:], truth_and_members[:, 0]
    ss = M.spread_skill(fl, yl)["spread_skill"]
    assert ss == pytest.approx(1.0, abs=0.03)
    rh = M.rank_histogram(fl, yl)
    assert len(rh) == m + 1 and M.rank_flatness(rh) < 0.05


def test_rank_histogram_ties_broken_uniformly():
    fl = torch.zeros((100, 4, 100), device=DEV)
    yl = torch.zeros((100, 100), device=DEV)  # all dry: every rank equally likely
    assert M.rank_flatness(M.rank_histogram(fl, yl)) < 0.05


def test_brier_auc_contingency():
    p = torch.tensor([0.9, 0.8, 0.2, 0.1], device=DEV)
    o = torch.tensor([1.0, 1.0, 0.0, 0.0], device=DEV)
    assert M.roc_auc(p, o) == pytest.approx(1.0)
    assert M.brier(p, o)["brier"] == pytest.approx((0.01 + 0.04 + 0.04 + 0.01) / 4)
    c = M.contingency(p, o)
    assert c["pod"] == 1.0 and c["far"] == 0.0 and c["csi"] == 1.0
    assert M.roc_auc(torch.full((4,), 0.5, device=DEV), o) == pytest.approx(0.5)


def test_fss_identical_is_one_and_disjoint_is_zero():
    mask = torch.ones((20, 20), dtype=torch.bool, device=DEV)
    a = torch.zeros((1, 20, 20), device=DEV)
    a[0, 5, 5] = 50
    b = torch.zeros_like(a)
    b[0, 15, 15] = 50
    assert M.fss(a, a, mask, 10, 3) == pytest.approx(1.0)
    assert M.fss(a, b, mask, 10, 1) == pytest.approx(0.0)


def test_psd_white_noise_flat_and_smooth_field_drops():
    g = torch.Generator(device=DEV).manual_seed(3)
    noise = torch.randn((64, 48, 48), generator=g, device=DEV)
    wl, p = M.radial_psd(noise)
    assert wl[0] > wl[-1]
    assert p[-5:].mean() / p[5:10].mean() == pytest.approx(1.0, abs=0.25)
    smooth = torch.nn.functional.avg_pool2d(noise[:, None], 5, stride=1, padding=2)[:, 0]
    _, ps = M.radial_psd(smooth)
    assert ps[-5:].mean() / p[-5:].mean() < 0.1


def test_largest_land_rectangle():
    mask = np.zeros((10, 12), dtype=bool)
    mask[2:7, 3:11] = True
    mask[0, 0] = True
    rs, cs = M.largest_land_rectangle(mask)
    assert (rs.start, rs.stop, cs.start, cs.stop) == (2, 7, 3, 11)


def test_climate_stats_dry_spell_and_wet_freq():
    s = torch.zeros((122, 1), device=DEV)
    s[::4] = 5.0  # wet on days 0, 4, ..., 120 -> 30 dry runs of length 3, plus day 121 (a run of 1)
    st = M.climate_stats(s, torch.tensor([4.0], device=DEV))
    assert st["dry_spell"].item() == pytest.approx(91 / 31)
    assert st["wet_freq"].item() == pytest.approx(31 / 122)
    assert st["r95p"].item() == pytest.approx(31 * 5.0)


def test_quantile_mapping_transfers_distribution():
    g = torch.Generator(device=DEV).manual_seed(4)
    x = torch.rand((5000, 3), generator=g, device=DEV) * 10  # model ~ U(0, 10)
    y = torch.rand((5000, 3), generator=g, device=DEV) ** 2 * 100  # obs, very different shape
    qm, qo = _sorted_quantiles(x, 1001), _sorted_quantiles(y, 1001)
    mapped = _interp_rows(x.T.contiguous(), qm, qo).T
    for q in (0.1, 0.5, 0.9, 0.99):
        assert torch.quantile(mapped[:, 0], q).item() == pytest.approx(torch.quantile(y[:, 0], q).item(), rel=0.05)
    # out-of-range values clamp to the extremes (Mishra et al. 2020 rule)
    far = _interp_rows(torch.tensor([[-5.0, 50.0]] * 3, device=DEV), qm, qo)
    assert torch.allclose(far[:, 0], qo[:, 0]) and torch.allclose(far[:, 1], qo[:, -1])
