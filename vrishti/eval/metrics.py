"""Verification metrics (plan §6), written in torch so they run on the GPU (D010).

Conventions
-----------
obs  : (T, H, W) float, mm/day, NaN off land
fcst : (T, M, H, W) float, mm/day; M = 1 for deterministic models
mask : (H, W) bool land mask
Pointwise metrics use land cells only. Spatial metrics (PSD, FSS) use the full fields with the mask.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

KM_PER_CELL = 0.25 * 111.0  # ~27.75 km per 0.25 deg cell (latitude spacing)


# ----------------------------------------------------------------------------- helpers

def land(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Select land cells: (..., H, W) -> (..., C)."""
    return x[..., mask]


def _nanfree(x: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0)


# ----------------------------------------------------------------------------- accuracy

def accuracy(fl: torch.Tensor, yl: torch.Tensor) -> dict[str, float]:
    """RMSE / MAE / bias of the ensemble mean. fl: (T, M, C), yl: (T, C)."""
    em = fl.mean(1)
    d = em - yl
    return {"rmse": d.pow(2).mean().sqrt().item(), "mae": d.abs().mean().item(), "bias": d.mean().item()}


# ----------------------------------------------------------------------------- probabilistic

def crps_ensemble(fl: torch.Tensor, yl: torch.Tensor, fair: bool = True) -> torch.Tensor:
    """Per-(day, cell) CRPS of an ensemble. fl: (T, M, C), yl: (T, C) -> (T, C).

    CRPS = E|X - y| - 1/2 E|X - X'|. The pairwise term uses the sorted-ensemble identity
    sum_ij |x_i - x_j| = 2 * sum_i (2i - M - 1) x_(i). `fair=True` divides it by M(M-1) instead of M^2
    (Ferro 2014), which makes the score unbiased for the M -> infinity ensemble. M = 1 reduces to MAE.
    """
    m = fl.shape[1]
    t1 = (fl - yl[:, None]).abs().mean(1)
    if m == 1:
        return t1
    xs = fl.sort(dim=1).values
    w = (2 * torch.arange(1, m + 1, device=fl.device, dtype=fl.dtype) - m - 1)[None, :, None]
    pair_sum = 2 * (w * xs).sum(1)
    denom = 2 * m * (m - 1) if fair else 2 * m * m
    return t1 - pair_sum / denom


def spread_skill(fl: torch.Tensor, yl: torch.Tensor) -> dict[str, float]:
    """Spread-skill ratio with the finite-ensemble correction sqrt((M+1)/M) (Fortin et al. 2014). 1 = calibrated."""
    m = fl.shape[1]
    if m == 1:
        return {"spread": 0.0, "spread_skill": float("nan")}
    rmse = (fl.mean(1) - yl).pow(2).mean().sqrt()
    spread = fl.var(1, unbiased=True).mean().sqrt()
    return {"spread": spread.item(), "spread_skill": (math.sqrt((m + 1) / m) * spread / rmse).item()}


def rank_histogram(fl: torch.Tensor, yl: torch.Tensor, seed: int = 0) -> np.ndarray:
    """Normalised rank histogram (M + 1 bins). Ties (e.g. many zeros) are broken uniformly at random."""
    m = fl.shape[1]
    less = (fl < yl[:, None]).sum(1)
    eq = (fl == yl[:, None]).sum(1)
    g = torch.Generator(device=fl.device).manual_seed(seed)
    u = torch.rand(less.shape, generator=g, device=fl.device)
    rank = less + torch.floor(u * (eq + 1)).long()
    h = torch.bincount(rank.flatten(), minlength=m + 1).double()
    return (h / h.sum()).cpu().numpy()


def rank_flatness(hist: np.ndarray) -> float:
    """Mean absolute deviation of (M+1)*freq from 1; 0 = perfectly flat."""
    return float(np.abs(hist * len(hist) - 1).mean())


# ----------------------------------------------------------------------------- extremes

def event_probability(fl: torch.Tensor, thr: float) -> torch.Tensor:
    return (fl >= thr).float().mean(1)


def brier(p: torch.Tensor, o: torch.Tensor) -> dict[str, float]:
    bs = (p - o).pow(2).mean().item()
    obar = o.mean().item()
    unc = obar * (1 - obar)
    return {"brier": bs, "base_rate": obar, "bss_vs_sample_clim": 1 - bs / unc if unc > 0 else float("nan")}


def reliability(p: torch.Tensor, o: torch.Tensor, n_bins: int = 10) -> dict[str, list[float]]:
    """Reliability-diagram data: mean forecast prob, observed frequency and count per bin."""
    idx = torch.clamp((p * n_bins).long(), max=n_bins - 1).flatten()
    cnt = torch.bincount(idx, minlength=n_bins).double()
    sp = torch.bincount(idx, weights=p.flatten().double(), minlength=n_bins)
    so = torch.bincount(idx, weights=o.flatten().double(), minlength=n_bins)
    safe = cnt.clamp(min=1)
    return {"p_mean": (sp / safe).tolist(), "o_freq": (so / safe).tolist(), "count": cnt.tolist()}


def roc_auc(p: torch.Tensor, o: torch.Tensor, levels: int = 1000) -> float:
    """Exact Mann-Whitney AUC for probabilities discretised to 1/levels (ties count half)."""
    k = torch.round(p.flatten() * levels).long()
    ob = o.flatten() > 0.5
    hp = torch.bincount(k[ob], minlength=levels + 1).double()
    hn = torch.bincount(k[~ob], minlength=levels + 1).double()
    n_pos, n_neg = hp.sum(), hn.sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    below = torch.cumsum(hn, 0) - hn
    return ((hp * (below + 0.5 * hn)).sum() / (n_pos * n_neg)).item()


def contingency(p: torch.Tensor, o: torch.Tensor, p_thr: float = 0.5) -> dict[str, float]:
    """POD / FAR / CSI with the event forecast when P >= p_thr (the value itself for deterministic models)."""
    f = p >= p_thr
    ob = o > 0.5
    hits = (f & ob).sum().item()
    misses = (~f & ob).sum().item()
    fa = (f & ~ob).sum().item()

    def div(a, b):
        return a / b if b > 0 else float("nan")

    return {"pod": div(hits, hits + misses), "far": div(fa, hits + fa), "csi": div(hits, hits + misses + fa)}


# ----------------------------------------------------------------------------- spatial

def largest_land_rectangle(mask: np.ndarray) -> tuple[slice, slice]:
    """Largest axis-aligned all-land rectangle (histogram-stack method); used for FFT-based spectra."""
    h, w = mask.shape
    heights = np.zeros(w, dtype=int)
    best = (0, 0, 0, 0, 0)  # area, r0, r1, c0, c1
    for r in range(h):
        heights = np.where(mask[r], heights + 1, 0)
        stack: list[int] = []
        for c in range(w + 1):
            cur = heights[c] if c < w else 0
            while stack and heights[stack[-1]] >= cur:
                top = stack.pop()
                hgt = heights[top]
                left = stack[-1] + 1 if stack else 0
                area = hgt * (c - left)
                if area > best[0]:
                    best = (area, r - hgt + 1, r + 1, left, c)
            stack.append(c)
    _, r0, r1, c0, c1 = (int(v) for v in best)
    return slice(r0, r1), slice(c0, c1)


def radial_psd(fields: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Radially averaged power spectrum of (N, h, w) fields (Hann-windowed, mean removed).

    Returns wavelengths in km (descending) and the mean power per radial wavenumber bin.
    """
    _, h, w = fields.shape
    x = fields - fields.mean(dim=(1, 2), keepdim=True)
    win = torch.hann_window(h, periodic=False, device=x.device)[:, None] * torch.hann_window(
        w, periodic=False, device=x.device)[None, :]
    spec = torch.fft.fft2(x * win).abs().pow(2).mean(0)  # (h, w)
    ky = torch.fft.fftfreq(h, device=x.device)[:, None]
    kx = torch.fft.fftfreq(w, device=x.device)[None, :]
    kr = torch.sqrt(kx**2 + ky**2)  # cycles per cell
    dk = 1.0 / max(h, w)
    kbin = torch.round(kr / dk).long()
    nb = int(min(h, w) // 2)  # up to Nyquist along the short side
    sel = (kbin >= 1) & (kbin <= nb)
    p = torch.bincount(kbin[sel], weights=spec[sel].double(), minlength=nb + 1)
    c = torch.bincount(kbin[sel], minlength=nb + 1).double().clamp(min=1)
    psd = (p / c)[1:].cpu().numpy()
    k = np.arange(1, nb + 1) * dk
    return KM_PER_CELL / k, psd


def fss(fcst_f: torch.Tensor, obs_f: torch.Tensor, mask: torch.Tensor, thr: float, n: int) -> float:
    """Fractions Skill Score (Roberts & Lean 2008) over land, for one threshold and an n x n window.

    fcst_f, obs_f: (N, H, W) with NaN off land. Fractions are normalised by the land fraction in each window.
    """
    lm = mask.float()[None, None]
    bf = ((_nanfree(fcst_f) >= thr) & mask).float()[:, None]
    bo = ((_nanfree(obs_f) >= thr) & mask).float()[:, None]
    pad = n // 2
    den = F.avg_pool2d(lm, n, stride=1, padding=pad, count_include_pad=True).clamp(min=1e-6)
    pf = F.avg_pool2d(bf, n, stride=1, padding=pad, count_include_pad=True) / den
    po = F.avg_pool2d(bo, n, stride=1, padding=pad, count_include_pad=True) / den
    pf, po = pf[:, 0][:, mask], po[:, 0][:, mask]
    mse = (pf - po).pow(2).sum()
    ref = pf.pow(2).sum() + po.pow(2).sum()
    return (1 - mse / ref).item() if ref > 0 else float("nan")


# ----------------------------------------------------------------------------- climate statistics

def quantiles_sorted(x: torch.Tensor, qs: list[float]) -> list[float]:
    """Quantiles via a full sort (torch.quantile has an input-size limit)."""
    s = x.flatten().sort().values
    n = s.numel()
    return [s[min(n - 1, round(q * (n - 1)))].item() for q in qs]


def climate_stats(series: torch.Tensor, r95_thr: torch.Tensor, days_per_season: int = 122) -> dict[str, torch.Tensor]:
    """Per-cell climate statistics. series: (T, C) mm/day with T = seasons * days_per_season.

    Returns per-cell tensors: wet-day frequency (>= 1 mm), mean seasonal total, R95p (seasonal sum of rain on
    days above the train-period 95th percentile of wet days), mean dry-spell length (< 1 mm runs).
    """
    t, c = series.shape
    s = series.reshape(t // days_per_season, days_per_season, c)
    wet = s >= 1.0
    dry = ~wet
    starts = dry & torch.cat([torch.ones_like(dry[:, :1]), ~dry[:, :-1]], dim=1)
    return {
        "wet_freq": wet.float().mean(dim=(0, 1)),
        "season_total": s.sum(1).mean(0),
        "r95p": torch.where(s > r95_thr, s, torch.zeros_like(s)).sum(1).mean(0),
        "dry_spell": dry.sum(dim=(0, 1)).float() / starts.sum(dim=(0, 1)).float().clamp(min=1),
    }
