"""Model-ready tensors, held entirely on the GPU (D010): normalisation, target transform, statics.

Train split (3,660 days) as float32 on the GPU:
  inputs  (T, 32, 31, 31)  ~0.45 GB  8 ERA5 vars x 4 aligned 6-hourly steps (D008), standardised
  target  (T, 136, 136)    ~0.27 GB  log1p(rain), standardised over land; 0 off land
  statics (6, 136, 136)             orography, orography std, land-sea mask, IMD land mask, + sin/cos doy per day
Normalisation statistics come from train years only and are cached in data/norm_stats.json.

Ablations (plan §7, D018) are a config dict applied here, so every model keeps the same architecture:
  drop_vars: [ERA5 variable, ...]   those variables' 4 step channels are set to 0 (their standardised mean)
  no_static: true                   orography, orography std and land-sea mask set to 0 (IMD mask and doy kept)
  target_power: 0.25                target transform rain**p instead of log1p (stats recomputed on train)
  direct: true                      diffusion learns rain itself, with mu = 0 (handled by the trainers)
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from vrishti import DATA, data

NORM_PATH = DATA / "norm_stats.json"
LOG_VARS = {"total_precipitation_6hr"}  # skewed inputs: log1p before standardising


def compute_norm_stats() -> dict:
    """Train-only statistics for inputs, target and statics; written to data/norm_stats.json."""
    _, days = data.imd("train")
    x = data.era5_steps(days)  # (T, V, 4, 31, 31)
    stats: dict = {"inputs": {}}
    for i, v in enumerate(data.ERA5_VARS):
        a = x[:, i].astype(np.float64)
        if v in LOG_VARS:
            a = np.log1p(np.clip(a, 0, None))
        stats["inputs"][v] = {"mean": float(a.mean()), "std": float(a.std()), "log1p": v in LOG_VARS}
    obs, _ = data.imd("train")
    y = np.log1p(obs[:, data.land_mask()].astype(np.float64))
    stats["target"] = {"transform": "log1p", "mean": float(y.mean()), "std": float(y.std())}
    st = np.load(DATA / "static.npz")
    stats["static"] = {k: {"mean": float(st[k].mean()), "std": float(st[k].std())}
                       for k in ("orography_m", "standard_deviation_of_orography")}
    NORM_PATH.write_text(json.dumps(stats, indent=2))
    return stats


def load_norm_stats() -> dict:
    return json.loads(NORM_PATH.read_text()) if NORM_PATH.exists() else compute_norm_stats()


@dataclass
class TargetTransform:
    mean: float
    std: float
    power: float | None = None  # None: log1p; else rain**power

    def forward(self, rain_mm: torch.Tensor) -> torch.Tensor:
        r = rain_mm.clamp(min=0)
        return ((r.pow(self.power) if self.power else torch.log1p(r)) - self.mean) / self.std

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        u = z * self.std + self.mean
        return u.clamp(min=0).pow(1 / self.power) if self.power else torch.expm1(u).clamp(min=0)


def target_transform(stats: dict | None = None) -> TargetTransform:
    s = (stats or load_norm_stats())["target"]
    return TargetTransform(s["mean"], s["std"], s.get("power"))


def ablation_stats(stats: dict, ablation: dict | None) -> dict:
    """Copy of the norm stats with the target statistics recomputed (train years only) for a power transform."""
    p = (ablation or {}).get("target_power")
    if not p:
        return stats
    obs, _ = data.imd("train")
    y = np.power(obs[:, data.land_mask()].astype(np.float64).clip(0, None), p)
    return {**stats, "target": {"transform": f"pow{p}", "power": float(p), "mean": float(y.mean()),
                                "std": float(y.std())}}


def normalise_inputs(x: np.ndarray, stats: dict) -> np.ndarray:
    """(T, V, S, 31, 31) raw ERA5 -> (T, V*S, 31, 31) standardised float32."""
    out = np.empty_like(x, dtype=np.float32)
    for i, v in enumerate(data.ERA5_VARS):
        s = stats["inputs"][v]
        a = np.log1p(np.clip(x[:, i], 0, None)) if s["log1p"] else x[:, i]
        out[:, i] = (a - s["mean"]) / s["std"]
    return out.reshape(x.shape[0], -1, *x.shape[-2:])


def static_fields(stats: dict) -> np.ndarray:
    """(4, 136, 136): standardised orography, orography std, land-sea mask, IMD land mask."""
    st = np.load(DATA / "static.npz")
    o = (st["orography_m"] - stats["static"]["orography_m"]["mean"]) / stats["static"]["orography_m"]["std"]
    sd = st["standard_deviation_of_orography"]
    s = (sd - stats["static"]["standard_deviation_of_orography"]["mean"]) / stats["static"][
        "standard_deviation_of_orography"]["std"]
    return np.stack([o, s, st["land_sea_mask"], data.land_mask().astype(np.float32)]).astype(np.float32)


def doy_features(days) -> np.ndarray:
    """(T, 2) sin/cos of day of year."""
    ang = 2 * np.pi * (days.dayofyear.values - 1) / 365.25
    return np.stack([np.sin(ang), np.cos(ang)], axis=1).astype(np.float32)


class GPUSplit:
    """One split (or a given set of dates) resident on the GPU. Index with a LongTensor of day indices to get a batch."""

    def __init__(self, split: str | pd.DatetimeIndex, dev: torch.device, stats: dict | None = None, with_target: bool = True,
                 ablation: dict | None = None):
        stats = stats or load_norm_stats()
        obs, days = data.imd(split) if isinstance(split, str) else data.imd_days(split)
        self.days = days
        self.dev = dev
        self.inputs = torch.from_numpy(normalise_inputs(data.era5_steps(days), stats)).to(dev)
        self.statics = torch.from_numpy(static_fields(stats)).to(dev)
        ab = ablation or {}
        n_steps = self.inputs.shape[1] // len(data.ERA5_VARS)
        for v in ab.get("drop_vars", []):
            i = data.ERA5_VARS.index(v)
            self.inputs[:, i * n_steps:(i + 1) * n_steps] = 0.0
        if ab.get("no_static"):
            self.statics[:3] = 0.0
        self.doy = torch.from_numpy(doy_features(days)).to(dev)
        self.mask = torch.from_numpy(data.land_mask()).to(dev)
        self.tt = target_transform(stats)
        self.obs_mm = torch.from_numpy(obs).to(dev) if with_target else None
        self.target = (torch.where(self.mask, self.tt.forward(torch.nan_to_num(self.obs_mm)), 0.0)
                       if with_target else None)

    def __len__(self) -> int:
        return self.inputs.shape[0]

    def static_batch(self, idx: torch.Tensor) -> torch.Tensor:
        """(B, 6, 136, 136): the 4 static maps plus sin/cos doy broadcast as constant channels."""
        b = idx.shape[0]
        st = self.statics[None].expand(b, -1, -1, -1)
        d = self.doy[idx][:, :, None, None].expand(-1, -1, *st.shape[-2:])
        return torch.cat([st, d], dim=1)
