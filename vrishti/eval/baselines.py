"""Baselines B0-B2 (plan §5.3), computed with torch on the GPU (D010).

Each builder returns a forecast tensor (T, M, 136, 136) in mm/day with NaN off land.
All fitting uses train years (1981-2010) only.

  clim_mean : B0 deterministic, day-of-year mean per cell (11-day window, train years)
  clim_ens  : B0 probabilistic, the same calendar day in each of the 30 train years (30 members)
  bilinear  : B1, ERA5 24 h precip (D008 window) bilinearly interpolated to 0.25 deg
  bcsd      : B2, per-cell empirical quantile mapping of `bilinear` onto IMD (BCSD-style; Mishra et al. 2020
              clamp rule for out-of-range values)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from vrishti import data, grids

N_QUANTILES = 1001


def _calendar_key(days: pd.DatetimeIndex) -> np.ndarray:
    return days.month.values * 100 + days.day.values


def clim_ens(days: pd.DatetimeIndex, dev: torch.device) -> torch.Tensor:
    obs, tdays = data.imd("train")
    tkey, key = _calendar_key(tdays), _calendar_key(days)
    years = sorted(set(tdays.year))
    lookup = {(y, k): i for i, (y, k) in enumerate(zip(tdays.year, tkey, strict=True))}
    idx = np.array([[lookup[(y, k)] for y in years] for k in key])  # (T, 30)
    o = torch.from_numpy(obs).to(dev)
    return o[torch.from_numpy(idx).to(dev)]  # (T, 30, H, W)


def clim_mean(days: pd.DatetimeIndex, dev: torch.device, half_window: int = 5) -> torch.Tensor:
    obs, tdays = data.imd("train")
    o = torch.from_numpy(obs).to(dev)
    n_years = len(set(tdays.year))
    o = o.reshape(n_years, -1, *o.shape[-2:])  # (Y, 122, H, W), every season is 1 Jun - 30 Sep
    doy = o.mean(0)  # (122, H, W)
    k = 2 * half_window + 1
    padded = torch.cat([doy[:1].expand(half_window, -1, -1), doy, doy[-1:].expand(half_window, -1, -1)])
    smooth = padded.unfold(0, k, 1).mean(-1)  # (122, H, W); edges use repeated end values
    start = pd.Timestamp(year=2000, month=6, day=1)
    pos = np.array([(pd.Timestamp(year=2000, month=d.month, day=d.day) - start).days for d in days])
    return smooth[torch.from_numpy(pos).to(dev)][:, None]


def _bilinear_to_target(coarse: torch.Tensor) -> torch.Tensor:
    """(T, 31, 31) on the coarse grid -> (T, 136, 136) at the target-grid coordinates."""
    lon = torch.tensor(grids.TARGET_LON, dtype=torch.float32, device=coarse.device)
    lat = torch.tensor(grids.TARGET_LAT, dtype=torch.float32, device=coarse.device)
    gx = (lon - grids.COARSE_LON[0]) / (grids.COARSE_LON[-1] - grids.COARSE_LON[0]) * 2 - 1
    gy = (lat - grids.COARSE_LAT[0]) / (grids.COARSE_LAT[-1] - grids.COARSE_LAT[0]) * 2 - 1
    gyy, gxx = torch.meshgrid(gy, gx, indexing="ij")
    grid = torch.stack([gxx, gyy], dim=-1)[None].expand(coarse.shape[0], -1, -1, -1)
    out = F.grid_sample(coarse[:, None], grid, mode="bilinear", align_corners=True)
    return out[:, 0].clamp(min=0)


def bilinear(days: pd.DatetimeIndex, dev: torch.device) -> torch.Tensor:
    coarse = torch.from_numpy(data.era5_daily_precip(days)).to(dev)
    out = _bilinear_to_target(coarse)
    mask = torch.from_numpy(data.land_mask()).to(dev)
    return torch.where(mask, out, torch.full_like(out, float("nan")))[:, None]


def _sorted_quantiles(x: torch.Tensor, n_q: int) -> torch.Tensor:
    """x: (T, C) -> (C, n_q) empirical quantiles by linear interpolation of the sorted sample."""
    s = x.sort(dim=0).values  # (T, C)
    pos = torch.linspace(0, x.shape[0] - 1, n_q, device=x.device)
    lo = pos.floor().long()
    hi = pos.ceil().long()
    frac = (pos - lo)[:, None]
    return (s[lo] * (1 - frac) + s[hi] * frac).T.contiguous()


def _interp_rows(xq: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor) -> torch.Tensor:
    """Row-wise linear interpolation with clamping. xq: (C, T); xp, fp: (C, Q) with xp non-decreasing.

    For ties in xp (e.g. many quantiles equal to 0), the query is placed midway between the leftmost
    and rightmost matching quantile, so a tied value maps to the middle of its probability mass.
    """
    q = xp.shape[1]
    left = torch.searchsorted(xp, xq, right=False)
    right = torch.searchsorted(xp, xq, right=True)
    i = ((left + right) // 2).clamp(1, q - 1)
    x0, x1 = xp.gather(1, i - 1), xp.gather(1, i)
    f0, f1 = fp.gather(1, i - 1), fp.gather(1, i)
    w = torch.where(x1 > x0, (xq - x0) / (x1 - x0), torch.full_like(xq, 0.5)).clamp(0, 1)
    out = f0 + w * (f1 - f0)
    out = torch.where(xq <= xp[:, :1], fp[:, :1].expand_as(out), out)  # clamp below range
    return torch.where(xq >= xp[:, -1:], fp[:, -1:].expand_as(out), out)  # clamp above range


class QuantileMapper:
    """Per-land-cell empirical quantile mapping from bilinear ERA5 to IMD, fit on train years."""

    def __init__(self, dev: torch.device, n_q: int = N_QUANTILES):
        obs, tdays = data.imd("train")
        mask = data.land_mask()
        self.mask = torch.from_numpy(mask).to(dev)
        y = torch.from_numpy(obs).to(dev)[:, self.mask]  # (T, C)
        x = bilinear(tdays, dev)[:, 0][:, self.mask]
        self.q_model = _sorted_quantiles(x, n_q)
        self.q_obs = _sorted_quantiles(y, n_q)

    def __call__(self, days: pd.DatetimeIndex, dev: torch.device) -> torch.Tensor:
        b = bilinear(days, dev)[:, 0]  # (T, H, W)
        xl = b[:, self.mask].T.contiguous()  # (C, T)
        mapped = _interp_rows(xl, self.q_model, self.q_obs).T
        out = torch.full_like(b, float("nan"))
        out[:, self.mask] = mapped.clamp(min=0)
        return out[:, None]


def build(name: str, days: pd.DatetimeIndex, dev: torch.device) -> torch.Tensor:
    if name == "clim_mean":
        return clim_mean(days, dev)
    if name == "clim_ens":
        return clim_ens(days, dev)
    if name == "bilinear":
        return bilinear(days, dev)
    if name == "bcsd":
        return QuantileMapper(dev)(days, dev)
    raise ValueError(f"unknown baseline {name!r}")


BASELINES = ("clim_mean", "clim_ens", "bilinear", "bcsd")
