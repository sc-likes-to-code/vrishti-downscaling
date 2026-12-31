"""Run the trained model on chosen dates: load both checkpoints once, then downscale any days in data/.

  from vrishti.predict import Downscaler
  unet_mm, members_mm = Downscaler()("2018-08-16", steps=12, n_members=16)
"""

from __future__ import annotations

import pandas as pd
import torch

from vrishti import ROOT
from vrishti.dataset import GPUSplit
from vrishti.device import get_device
from vrishti.eval.forecasts import FINAL, checkpoint_path, load_regressor
from vrishti.sample import ensemble_mm
from vrishti.train_diffusion import build_model
from vrishti.train_unet import predict_z


class Downscaler:
    """Frozen U-Net mean plus residual diffusion. Default: the final fourth-root model (D026); "diffusion_old" for the
    2016-2022 headline model."""

    def __init__(self, dev: torch.device | None = None, name: str = FINAL):
        self.dev = dev or get_device()
        self.ck = torch.load(checkpoint_path(name), map_location=self.dev, weights_only=False)
        self.cfg = self.ck["config"]
        if (self.cfg.get("ablation") or {}).get("direct"):
            raise ValueError("direct-diffusion checkpoints have no U-Net mean")
        self.unet, _ = load_regressor(self.dev, ROOT / self.cfg["unet_checkpoint"])
        self.model = build_model(self.cfg, self.ck["sigma_data"]).to(self.dev)
        self.model.load_state_dict({k: v.float() for k, v in self.ck["model"].items()})
        self.model.eval()

    @torch.no_grad()
    def __call__(self, days, steps: int = 12, n_members: int = 16, seed: int = 0):
        """(U-Net (T, 136, 136), members (T, M, 136, 136)) in mm/day as numpy arrays, NaN off land."""
        days = pd.DatetimeIndex([days] if isinstance(days, (str, pd.Timestamp)) else days)
        split = GPUSplit(days, self.dev, self.ck["norm_stats"], with_target=False,
                         ablation=self.cfg.get("ablation"))
        mu = predict_z(self.unet, split)
        unet = torch.where(split.mask, split.tt.inverse(mu), float("nan"))
        e = self.cfg["edm"]
        ens = ensemble_mm(self.model, split, mu, torch.arange(len(days), device=self.dev), n_members, steps,
                          e["sigma_min"], e["sigma_max"], seed=seed, bf16=self.cfg["train"]["bf16"])
        return unet.cpu().numpy(), ens.cpu().numpy()
