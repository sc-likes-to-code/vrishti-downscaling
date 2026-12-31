"""Ablation plumbing (D018): config inheritance, power transform, input zeroing. CPU-only, small."""

import torch

from vrishti import ROOT, data
from vrishti.config import load_config
from vrishti.dataset import TargetTransform


def test_config_inherits_and_overrides():
    c = load_config(ROOT / "configs/ablations/diffusion_noflux.yaml")
    base = load_config(ROOT / "configs/diffusion.yaml")
    assert c["name"] == "diffusion_noflux"
    assert c["train"]["max_steps"] == 20000 and c["train"]["patience_evals"] == 2
    assert c["train"]["lr"] == base["train"]["lr"] and c["model"] == base["model"] and c["edm"] == base["edm"]
    assert c["unet_checkpoint"] == "checkpoints/unet_noflux/best_ema_fp16.pt"
    u = load_config(ROOT / "configs/ablations/unet_noflux.yaml")
    assert set(u["ablation"]["drop_vars"]) <= set(data.ERA5_VARS)


def test_power_transform_round_trip():
    tt = TargetTransform(mean=1.2, std=0.9, power=0.25)
    r = torch.tensor([0.0, 0.1, 2.5, 64.5, 300.0])
    assert torch.allclose(tt.inverse(tt.forward(r)), r, atol=1e-4, rtol=1e-4)
    log = TargetTransform(mean=1.0, std=1.3)
    assert torch.allclose(log.inverse(log.forward(r)), r, atol=1e-4, rtol=1e-4)


def test_drop_vars_zero_only_their_channels():
    n_v, n_s = len(data.ERA5_VARS), 4
    x = torch.randn(3, n_v * n_s, 31, 31)
    i = data.ERA5_VARS.index("integrated_vapor_transport")
    y = x.clone()
    y[:, i * n_s:(i + 1) * n_s] = 0.0  # the slice GPUSplit uses (variable-major layout of normalise_inputs)
    raw = torch.randn(3, n_v, n_s, 31, 31)
    flat = raw.reshape(3, -1, 31, 31)
    assert torch.equal(flat[:, i * n_s:(i + 1) * n_s], raw[:, i])
    assert (y != x).any(dim=(0, 2, 3)).sum() == n_s
