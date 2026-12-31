"""Phase 6 ablations 4 and 5 (plan §7): inference-only, VALIDATION only, on the frozen diffusion model.

  4. Sampling steps (8, 12, 18, 32): CRPS, spread-skill, PSD log-ratio and latency (s per member-day).
  5. Ensemble size (2, 4, 8, 16, 32): one 32-member draw; CRPS etc. for every disjoint group of m members,
     averaged over the 32/m groups (less noisy than taking only the first m).

Every `--stride`-th validation day (default 5, 122 days, the calibration subset). Default sampler (D017).
Writes results/ablation_steps.csv and results/ablation_ensemble_size.csv. Runs on the GPU.

Usage: python scripts/ablate_sampling.py [--which steps,size] [--stride 5]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vrishti import ROOT, data
from vrishti.device import get_device, peak_memory_gib
from vrishti.eval import metrics as M
from vrishti.eval.forecasts import diffusion

STEPS = (8, 12, 18, 32)
SIZES = (2, 4, 8, 16, 32)


def scores(fc: torch.Tensor, obs_t: torch.Tensor, mask: torch.Tensor, box, psd_o, small) -> dict[str, float]:
    fl, yl = fc[:, :, mask], obs_t[:, mask]
    rs, cs = box
    psd_f = np.mean([M.radial_psd(fc[:, m, rs, cs])[1] for m in range(fc.shape[1])], axis=0)
    return {"crps": M.crps_ensemble(fl, yl).mean().item(), **M.spread_skill(fl, yl),
            "rmse_ens_mean": (fl.mean(1) - yl).pow(2).mean().sqrt().item(),
            "rank_flatness": M.rank_flatness(M.rank_histogram(fl, yl)),
            "psd_logratio_lt200km": float(np.log10(np.maximum(psd_f[small], 1e-12)
                                                   / np.maximum(psd_o[small], 1e-12)).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="steps,size")
    ap.add_argument("--stride", type=int, default=5)
    args = ap.parse_args()
    which = set(args.which.split(","))
    dev = get_device()
    obs, _ = data.imd("val")
    idx = torch.arange(0, len(obs), args.stride, device=dev)
    mask = torch.from_numpy(data.land_mask()).to(dev)
    obs_t = torch.from_numpy(obs).to(dev)[idx]
    box = M.largest_land_rectangle(mask.cpu().numpy())
    wl, psd_o = M.radial_psd(obs_t[:, box[0], box[1]])
    small = wl < 200

    if "steps" in which:
        rows = []
        for n in STEPS:
            torch.cuda.reset_peak_memory_stats(dev)
            torch.cuda.synchronize(dev)
            t0 = time.time()
            fc = diffusion("val", dev, n_members=16, seed=7, sampler={"steps": n}, days_idx=idx)
            torch.cuda.synchronize(dev)
            sec = time.time() - t0  # includes loading the model and mu once (~10 s), same for every row
            r = {"steps": n, **scores(fc, obs_t, mask, box, psd_o, small),
                 "s_per_member_day": sec / (len(idx) * 16), "gpu_peak_gib": peak_memory_gib(dev)}
            rows.append(r)
            print(f"steps {n:3d}  CRPS {r['crps']:.3f}  spread-skill {r['spread_skill']:.3f}  "
                  f"psd {r['psd_logratio_lt200km']:+.3f}  {r['s_per_member_day']:.3f} s/member-day", flush=True)
            del fc
            torch.cuda.empty_cache()
        pd.DataFrame(rows).to_csv(ROOT / "results" / "ablation_steps.csv", index=False)

    if "size" in which:
        fc = diffusion("val", dev, n_members=max(SIZES), seed=11, days_idx=idx)
        rows = []
        for m in SIZES:
            groups = [scores(fc[:, g * m:(g + 1) * m], obs_t, mask, box, psd_o, small)
                      for g in range(max(SIZES) // m)]
            r = {"members": m, "n_groups": len(groups),
                 **{k: float(np.mean([gr[k] for gr in groups])) for k in groups[0]},
                 "crps_sd_between_groups": float(np.std([gr["crps"] for gr in groups]))}
            rows.append(r)
            print(f"members {m:3d}  CRPS {r['crps']:.3f} (sd {r['crps_sd_between_groups']:.3f}, {len(groups)} groups)  "
                  f"spread-skill {r['spread_skill']:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(ROOT / "results" / "ablation_ensemble_size.csv", index=False)


if __name__ == "__main__":
    main()
