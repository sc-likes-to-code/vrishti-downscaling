"""EDM components: noise schedule, preconditioning shapes, and the Heun sampler on an analytic problem."""

import torch

from vrishti.models.edm import ResidualDenoiser, edm_loss, heun_sample, karras_sigmas

DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def test_karras_sigmas_monotone_and_endpoints():
    s = karras_sigmas(18, 0.002, 80.0)
    assert len(s) == 19 and s[-1] == 0
    assert torch.isclose(s[0], torch.tensor(80.0, dtype=s.dtype)) and torch.isclose(s[-2], torch.tensor(0.002, dtype=s.dtype))
    assert (s[:-1].diff() < 0).all()


class GaussianOracle(torch.nn.Module):
    """Exact denoiser for data ~ N(0, sd^2): D(x; s) = x * sd^2 / (sd^2 + s^2)."""

    def __init__(self, sd):
        super().__init__()
        self.sd = sd

    def forward(self, x, sigma, cond):
        s = sigma.reshape(-1, 1, 1)
        return x * self.sd**2 / (self.sd**2 + s**2)


def _oracle_std_ratio(n_steps, sigma_max, sd=0.7):
    cond = torch.zeros(128, 1, 32, 32, device=DEV)
    g = torch.Generator(device=DEV).manual_seed(0)
    x = heun_sample(GaussianOracle(sd), cond, n_steps=n_steps, sigma_max=sigma_max, generator=g, bf16=False)
    assert abs(x.mean().item()) < 0.02
    return x.std().item() / sd


def test_heun_sampler_converges_to_true_spread():
    # with the exact denoiser the only error is ODE discretisation: it must vanish as steps grow
    assert abs(_oracle_std_ratio(128, 20.0) - 1) < 0.01


def test_heun_discretisation_inflation_at_config_settings():
    # D013: at 18 steps, sigma_max=20 inflates spread by ~3% (80 would give ~5%); guard against regressions
    r20, r80 = _oracle_std_ratio(18, 20.0), _oracle_std_ratio(18, 80.0)
    assert 1.0 < r20 < 1.045 and r20 < r80


def test_denoiser_shapes_and_loss_finite():
    m = ResidualDenoiser(0.6, chans=(8, 16, 16, 16), n_res=1, ctx_ch=8, emb_dim=32).to(DEV)
    b = 2
    cond = m.encode(torch.randn(b, 32, 31, 31, device=DEV), torch.randn(b, 6, 136, 136, device=DEV),
                    torch.randn(b, 136, 136, device=DEV))
    assert cond.shape == (b, 1 + 8 + 6, 136, 136)
    out = m(torch.randn(b, 136, 136, device=DEV), torch.tensor([0.1, 10.0], device=DEV), cond)
    assert out.shape == (b, 136, 136)
    mask = torch.ones(136, 136, dtype=torch.bool, device=DEV)
    loss = edm_loss(m, torch.randn(b, 136, 136, device=DEV), cond, mask)
    assert torch.isfinite(loss)


def test_churn_sampler_still_matches_gaussian():
    # stochastic churn must not change the target distribution with an exact denoiser
    cond = torch.zeros(128, 1, 32, 32, device=DEV)
    g = torch.Generator(device=DEV).manual_seed(1)
    x = heun_sample(GaussianOracle(0.7), cond, n_steps=64, sigma_max=20.0, generator=g, bf16=False,
                    s_churn=20.0, s_tmin=0.05, s_tmax=10.0)
    assert abs(x.std().item() / 0.7 - 1) < 0.03
