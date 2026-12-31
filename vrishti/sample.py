"""Ensemble generation: mu(x) from the frozen U-Net + diffusion residual samples, inverse-transformed to mm/day.

All on the GPU. Each day's conditioning is encoded once and repeated for its members.
"""

from __future__ import annotations

import torch

from vrishti.dataset import GPUSplit
from vrishti.models.edm import ResidualDenoiser, heun_sample


@torch.no_grad()
def ensemble_mm(model: ResidualDenoiser, split: GPUSplit, mu_z: torch.Tensor, days: torch.Tensor, n_members: int,
                n_steps: int = 18, sigma_min: float = 0.002, sigma_max: float = 80.0, batch: int = 16,
                seed: int = 0, bf16: bool = True, **churn) -> torch.Tensor:
    """(len(days), n_members, H, W) rain in mm/day (NaN off land). mu_z: (T, H, W) transformed-space U-Net output."""
    model.eval()
    g = torch.Generator(device=split.dev).manual_seed(seed)
    per = max(1, batch // n_members)
    # one preallocated output, filled in place: no growing list and no second full-size copy from cat/where
    # (the 854-day test ensemble is ~1 GB; the list + cat version ran out of memory on the 8 GB card)
    y = torch.empty((len(days), n_members, *mu_z.shape[-2:]), device=split.dev)
    off_land = ~split.mask
    for i in range(0, len(days), per):
        idx = days[i:i + per]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and split.dev.type == "cuda"):
            cond = model.encode(split.inputs[idx], split.static_batch(idx), mu_z[idx]).float()
        cond = cond.repeat_interleave(n_members, dim=0)
        r = heun_sample(model, cond, n_steps, sigma_min, sigma_max, generator=g, bf16=bf16, **churn)
        z = mu_z[idx].repeat_interleave(n_members, dim=0) + r
        chunk = split.tt.inverse(z).reshape(len(idx), n_members, *z.shape[-2:])
        chunk[:, :, off_land] = float("nan")
        y[i:i + len(idx)] = chunk
        del cond, r, z, chunk
    return y
