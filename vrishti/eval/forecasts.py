"""Forecast factory for the eval CLI: baselines plus trained models, all producing (T, M, 136, 136) on the GPU."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from vrishti import ROOT
from vrishti.eval import baselines

LEARNED = ("unet", "diffusion")
DIFFUSION_MEMBERS = 16


# D026: the 2016-2022 headline model was renamed when the fourth-root model became final. Saved configs and result
# files still use the original names, so those names keep working.
FINAL, OLD = "diffusion_pow025", "diffusion_old"
RENAMED = {"unet": "unet_old", "diffusion": "diffusion_old"}


def checkpoint_path(name: str) -> Path:
    """Weights of a trained model, by name; falls back to the new name of a renamed one."""
    path = ROOT / "checkpoints" / name / "best_ema_fp16.pt"
    if not path.exists() and name in RENAMED:
        path = ROOT / "checkpoints" / RENAMED[name] / "best_ema_fp16.pt"
    return path


def load_regressor(dev: torch.device, path=None):
    from vrishti.train_unet import build_model

    path = checkpoint_path(Path(path).parent.name if path else "unet")
    ck = torch.load(path, map_location=dev, weights_only=False)
    model = build_model(ck["config"]).to(dev)
    model.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    return model.eval(), ck


def unet(split: str, dev: torch.device, name: str = "unet") -> torch.Tensor:
    from vrishti.dataset import GPUSplit
    from vrishti.train_unet import predict_mm

    model, ck = load_regressor(dev, checkpoint_path(name))
    data = GPUSplit(split, dev, ck["norm_stats"], with_target=False, ablation=ck["config"].get("ablation"))
    return predict_mm(model, data, bf16=ck["config"]["train"]["bf16"])[:, None]


def diffusion(split: str, dev: torch.device, n_members: int = DIFFUSION_MEMBERS, seed: int = 0,
              sampler: dict | None = None, days_idx: torch.Tensor | None = None, name: str = "diffusion") -> torch.Tensor:
    """mu(x) + residual samples per day (plan §5.5 inference). `sampler` overrides the checkpoint's EDM settings
    (steps, sigma_min, sigma_max, s_churn, s_tmin, s_tmax, s_noise); `days_idx` selects a subset of days."""
    from vrishti.dataset import GPUSplit
    from vrishti.sample import ensemble_mm
    from vrishti.train_diffusion import build_model
    from vrishti.train_unet import predict_z

    ck = torch.load(checkpoint_path(name), map_location=dev, weights_only=False)
    cfg = ck["config"]
    ab = cfg.get("ablation") or {}
    reg, _ = load_regressor(dev, ROOT / cfg["unet_checkpoint"])
    data = GPUSplit(split, dev, ck["norm_stats"], with_target=False, ablation=ab)
    mu = torch.zeros(len(data), *data.mask.shape, device=dev) if ab.get("direct") else predict_z(reg, data)
    del reg
    model = build_model(cfg, ck["sigma_data"]).to(dev)
    model.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    e = {"steps": cfg["edm"]["steps"], "sigma_min": cfg["edm"]["sigma_min"], "sigma_max": cfg["edm"]["sigma_max"]}
    e.update(sampler or {})
    churn = {k: e[k] for k in ("s_churn", "s_tmin", "s_tmax", "s_noise") if k in e}
    idx = days_idx if days_idx is not None else torch.arange(len(data), device=dev)
    return ensemble_mm(model, data, mu, idx, n_members, int(e["steps"]), e["sigma_min"], e["sigma_max"],
                       seed=seed, bf16=cfg["train"]["bf16"], **churn)


def build(name: str, split: str, days: pd.DatetimeIndex, dev: torch.device, sampler: dict | None = None) -> torch.Tensor:
    if name.startswith("unet"):  # unet or an ablation, e.g. unet_nostatic (checkpoints/<name>/)
        return unet(split, dev, name)
    if name.startswith("diffusion"):
        return diffusion(split, dev, sampler=sampler, name=name)
    return baselines.build(name, days, dev)


ALL = (*baselines.BASELINES, *LEARNED)
