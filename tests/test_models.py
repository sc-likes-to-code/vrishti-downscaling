"""Shape and wiring checks for the Stage 1 model (small batch; runs on the GPU when available)."""

import torch

from vrishti.models.context_encoder import target_sampling_grid
from vrishti.models.unet import Regressor, UNet, n_params

DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def test_sampling_grid_hits_target_box():
    g = target_sampling_grid()
    assert g.shape == (1, 136, 136, 2)
    assert g.min() >= -1 and g.max() <= 1  # target box lies inside the coarse box


def test_unet_shape_and_embedding():
    m = UNet(5, 2, chans=(8, 16, 16, 16), n_res=1, emb_dim=12).to(DEV)
    x = torch.randn(2, 5, 136, 136, device=DEV)
    assert m(x, torch.randn(2, 12, device=DEV)).shape == (2, 2, 136, 136)


def test_regressor_shape_and_size():
    m = Regressor().to(DEV)
    assert 20e6 < n_params(m) < 40e6
    with torch.no_grad():
        y = m(torch.randn(1, 32, 31, 31, device=DEV), torch.randn(1, 6, 136, 136, device=DEV))
    assert y.shape == (1, 136, 136)
