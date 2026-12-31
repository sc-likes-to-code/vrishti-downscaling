"""Stage 2: EDM residual diffusion (Karras et al. 2022; CorrDiff residual design, plan §5.5).

The model learns p(r | x, mu, statics) for the residual r = y - mu(x) in transformed (log1p-standardised)
rain space, where mu is the frozen Stage 1 U-Net. The denoiser D(r_noisy; sigma, cond) uses EDM
preconditioning around a U-Net F:

    D = c_skip * r_noisy + c_out * F(c_in * r_noisy, cond, c_noise)
    c_skip = sd^2 / (s^2 + sd^2),  c_out = s * sd / sqrt(s^2 + sd^2),  c_in = 1 / sqrt(s^2 + sd^2),  c_noise = ln(s) / 4
    loss weight lambda(s) = (s^2 + sd^2) / (s * sd)^2,  ln(s) ~ N(P_mean, P_std^2)
"""

from __future__ import annotations

import math

import torch
from torch import nn

from vrishti.models.context_encoder import ContextEncoder
from vrishti.models.unet import UNet


class NoiseEmbedding(nn.Module):
    """Sinusoidal embedding of c_noise followed by an MLP."""

    def __init__(self, dim: int = 256, n_freq: int = 64):
        super().__init__()
        self.register_buffer("freqs", torch.exp(-math.log(10000) * torch.arange(n_freq) / n_freq), persistent=False)
        self.mlp = nn.Sequential(nn.Linear(2 * n_freq, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, c_noise: torch.Tensor) -> torch.Tensor:
        a = c_noise[:, None] * self.freqs[None] * 1000
        return self.mlp(torch.cat([a.sin(), a.cos()], dim=1))


class ResidualDenoiser(nn.Module):
    """EDM-preconditioned denoiser. Conditioning: mu (1 ch), encoded ERA5 context (ctx_ch), statics (n_static)."""

    def __init__(self, sigma_data: float, n_inputs: int = 32, n_static: int = 6, ctx_ch: int = 64,
                 emb_dim: int = 256, dropout: float = 0.1, **unet_kw):
        super().__init__()
        self.sigma_data = sigma_data
        self.ctx = ContextEncoder(n_inputs, cout=ctx_ch, dropout=dropout)
        self.emb = NoiseEmbedding(emb_dim)
        self.unet = UNet(1 + 1 + ctx_ch + n_static, 1, emb_dim=emb_dim, dropout=dropout, **unet_kw)

    def encode(self, inputs: torch.Tensor, statics: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        """Conditioning stack (B, 1 + ctx + static, H, W). Computed once per day and reused across sampler steps."""
        return torch.cat([mu[:, None], self.ctx(inputs), statics], dim=1)

    def forward(self, r_noisy: torch.Tensor, sigma: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        sd = self.sigma_data
        s = sigma.reshape(-1, 1, 1)
        c_skip = sd**2 / (s**2 + sd**2)
        c_out = s * sd / (s**2 + sd**2).sqrt()
        c_in = 1 / (s**2 + sd**2).sqrt()
        c_noise = sigma.log() / 4
        f = self.unet(torch.cat([(c_in * r_noisy)[:, None], cond], dim=1), self.emb(c_noise))[:, 0]
        return c_skip * r_noisy + c_out * f.float()


def edm_loss(model: ResidualDenoiser, r: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor,
             p_mean: float = -1.2, p_std: float = 1.2, generator: torch.Generator | None = None) -> torch.Tensor:
    """Weighted denoising loss on land cells. r: (B, H, W) clean residual."""
    b = r.shape[0]
    sigma = (torch.randn(b, device=r.device, generator=generator) * p_std + p_mean).exp()
    n = torch.randn(r.shape, device=r.device, generator=generator) * sigma[:, None, None]
    d = model(r + n, sigma, cond)
    sd = model.sigma_data
    w = ((sigma**2 + sd**2) / (sigma * sd) ** 2)[:, None, None]
    return (w * (d - r) ** 2 * mask).sum() / (mask.sum() * b)


def karras_sigmas(n: int, sigma_min: float, sigma_max: float, rho: float = 7.0, device=None) -> torch.Tensor:
    i = torch.arange(n, device=device, dtype=torch.float64)
    s = (sigma_max ** (1 / rho) + i / (n - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    return torch.cat([s, torch.zeros(1, device=device, dtype=torch.float64)])


@torch.no_grad()
def heun_sample(model: ResidualDenoiser, cond: torch.Tensor, n_steps: int = 18, sigma_min: float = 0.002,
                sigma_max: float = 80.0, rho: float = 7.0, generator: torch.Generator | None = None,
                bf16: bool = True, s_churn: float = 0.0, s_tmin: float = 0.0, s_tmax: float = float("inf"),
                s_noise: float = 1.0) -> torch.Tensor:
    """EDM Heun sampler (Karras et al. 2022). s_churn = 0 gives the deterministic Alg. 1; s_churn > 0 adds
    Alg. 2 stochastic churn on sigma in [s_tmin, s_tmax] (a calibration knob for ensemble spread).
    Returns residual samples (B, H, W)."""
    dev = cond.device
    b, _, h, w = cond.shape
    t = karras_sigmas(n_steps, sigma_min, sigma_max, rho, dev)
    x = torch.randn((b, h, w), device=dev, generator=generator, dtype=torch.float64) * t[0]

    def den(xc, s):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and dev.type == "cuda"):
            return model(xc.float(), torch.full((b,), float(s), device=dev), cond).double()

    for i in range(n_steps):
        tc, tn = t[i], t[i + 1]
        if s_churn > 0 and s_tmin <= tc <= s_tmax:
            gamma = min(s_churn / n_steps, 2**0.5 - 1)
            th = tc * (1 + gamma)
            eps = torch.randn(x.shape, device=dev, generator=generator, dtype=torch.float64) * s_noise
            x = x + (th**2 - tc**2).sqrt() * eps
            tc = th
        d = (x - den(x, tc)) / tc
        xn = x + (tn - tc) * d
        if tn > 0:
            d2 = (xn - den(xn, tn)) / tn
            xn = x + (tn - tc) * 0.5 * (d + d2)
        x = xn
    return x.float()
