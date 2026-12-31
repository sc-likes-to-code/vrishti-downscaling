"""Phase 5: tune diffusion inference settings for calibration on VALIDATION only (plan §5, §6 target 2).

For each sampler setting, draws 16-member ensembles on every `--stride`-th validation day and reports CRPS,
spread-skill and rank-histogram flatness. Writes results/calibration_sweep.csv. Runs on the GPU.

Usage: python scripts/calibrate_sampler.py [--stride 5] [--grid default|noise|psd]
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
from vrishti.device import get_device
from vrishti.eval import metrics as M
from vrishti.eval.forecasts import diffusion

# Per-step churn is gamma = min(s_churn / steps, sqrt(2) - 1), so with 18 steps any s_churn >= 7.5 hits the cap:
# the grid uses one sub-cap value (5 -> gamma 0.28) and the cap itself, then raises s_noise above 1, which adds
# more noise than the churn step assumes and is the knob that widens an under-dispersed ensemble (D014).
_C = {"s_tmin": 0.05, "s_tmax": 10}
GRID = [
    {"steps": 18},
    {"steps": 32},
    {"steps": 18, "s_churn": 5, **_C},
    {"steps": 18, "s_churn": 40, **_C},
    {"steps": 18, "s_churn": 40, "s_noise": 1.03, **_C},
    {"steps": 18, "s_churn": 40, "s_noise": 1.07, **_C},
    {"steps": 18, "s_churn": 40, "s_noise": 1.12, **_C},
]
# Second pass (D015): the first grid's best calibrated setting was its last one, with CRPS and spread-skill both
# still improving as s_noise rose, so the optimum lies beyond the grid edge. Validation only.
GRIDS = {"default": GRID, "noise": [{"steps": 18, "s_churn": 40, "s_noise": n, **_C} for n in (1.17, 1.22, 1.30)]}
# Third pass (D016): s_noise 1.30 left 4x too much fine-scale power (PSD log-ratio +0.59 on full validation).
# Raising s_tmin stops the extra noise before the low-sigma steps that draw fine detail. Scored with PSD too.
_ch = {"steps": 18, "s_churn": 40, "s_tmax": 10}
GRIDS["psd"] = [{"steps": 18},
                {**_ch, "s_noise": 1.17, "s_tmin": 0.05}, {**_ch, "s_noise": 1.22, "s_tmin": 0.05},
                {**_ch, "s_noise": 1.30, "s_tmin": 0.05}, {**_ch, "s_noise": 1.30, "s_tmin": 0.5},
                {**_ch, "s_noise": 1.30, "s_tmin": 2.0}, {**_ch, "s_noise": 1.45, "s_tmin": 0.5},
                {**_ch, "s_noise": 1.45, "s_tmin": 2.0}]
PSD_MAX = 0.15  # success target 4


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--members", type=int, default=16)
    ap.add_argument("--grid", default="default", choices=list(GRIDS))
    args = ap.parse_args()
    dev = get_device()
    obs, _ = data.imd("val")
    idx = torch.arange(0, len(obs), args.stride, device=dev)
    mask = torch.from_numpy(data.land_mask()).to(dev)
    obs_t = torch.from_numpy(obs).to(dev)[idx]
    yl = obs_t[:, mask]
    rs, cs = M.largest_land_rectangle(mask.cpu().numpy())
    wl, psd_o = M.radial_psd(obs_t[:, rs, cs])
    small = wl < 200
    rows = []
    for cfg in GRIDS[args.grid]:
        t0 = time.time()
        fc = diffusion("val", dev, n_members=args.members, seed=7, sampler=cfg, days_idx=idx)
        fl = fc[:, :, mask]
        rh = M.rank_histogram(fl, yl)
        r = {"setting": ",".join(f"{k}={v}" for k, v in cfg.items()), **M.accuracy(fl, yl),
             "crps": M.crps_ensemble(fl, yl).mean().item(), **M.spread_skill(fl, yl),
             "rank_flatness": M.rank_flatness(rh), "rank_lowest": rh[0], "rank_highest": rh[-1],
             "minutes": (time.time() - t0) / 60}
        if args.grid == "psd":
            psd_f = np.mean([M.radial_psd(fc[:, m, rs, cs])[1] for m in range(fc.shape[1])], axis=0)
            r["psd_logratio_lt200km"] = float(np.log10(np.maximum(psd_f[small], 1e-12)
                                                       / np.maximum(psd_o[small], 1e-12)).mean())
        rows.append(r)
        print(f"{r['setting']:<45} CRPS {r['crps']:.3f}  spread-skill {r['spread_skill']:.3f}  "
              f"flatness {r['rank_flatness']:.3f}  psd {r.get('psd_logratio_lt200km', float('nan')):+.3f}  "
              f"[{r['minutes']:.1f} min]", flush=True)
        del fc, fl
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    out = ROOT / "results" / ("calibration_sweep_psd.csv" if args.grid == "psd" else "calibration_sweep.csv")
    if args.grid == "noise" and out.exists():  # later passes add to the first pass's rows
        df = pd.concat([pd.read_csv(out), df], ignore_index=True).drop_duplicates("setting", keep="last")
    df.to_csv(out, index=False)
    select(df)


def select(df: pd.DataFrame) -> str | None:
    """Lowest CRPS with spread-skill in [0.8, 1.2] (and |PSD log-ratio| <= PSD_MAX when scored); None if none."""
    keep = (df.spread_skill >= 0.8) & (df.spread_skill <= 1.2)
    rule = "spread-skill 0.8-1.2"
    if "psd_logratio_lt200km" in df.columns:
        keep &= df.psd_logratio_lt200km.abs() <= PSD_MAX
        rule += f" and |PSD| <= {PSD_MAX}"
    ok = df[keep]
    if not len(ok):
        print(f"\nno setting meets {rule}")
        return None
    best = ok.sort_values("crps").iloc[0].setting
    print(f"\nselected (lowest CRPS within {rule}): {best}")
    return best


if __name__ == "__main__":
    main()
