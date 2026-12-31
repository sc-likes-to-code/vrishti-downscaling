"""Full metric suite (plan §6) for one forecast tensor, all on the GPU."""

from __future__ import annotations

import numpy as np
import torch

from vrishti import data
from vrishti.eval import metrics as M

THRESHOLDS = (data.HEAVY_MM, data.VERY_HEAVY_MM)
FSS_THRESHOLDS = (10.0, data.HEAVY_MM)
FSS_WINDOWS = (1, 3, 5, 7)  # cells: ~28, 83, 139, 194 km
QQ_LEVELS = (0.5, 0.9, 0.95, 0.99, 0.999)
CLIMATE_MEMBERS = 8  # members used for climate statistics and QQ (cost control)
CHUNK = 128  # days per chunk for spatial metrics


def train_r95_threshold(dev: torch.device) -> torch.Tensor:
    """Per-land-cell 95th percentile of train-period wet days (>= 1 mm). Shape (C,)."""
    obs, _ = data.imd("train")
    mask = torch.from_numpy(data.land_mask()).to(dev)
    y = torch.from_numpy(obs).to(dev)[:, mask]
    y = torch.where(y >= 1.0, y, torch.full_like(y, float("nan")))
    out = [torch.nanquantile(y[:, i:i + 1024], 0.95, dim=0) for i in range(0, y.shape[1], 1024)]
    return torch.cat(out)


def evaluate(fcst: torch.Tensor, obs: torch.Tensor, mask: torch.Tensor, r95_thr: torch.Tensor) -> tuple[dict, dict]:
    """fcst (T, M, H, W), obs (T, H, W) on the same device. Returns (scalar summary, extras for plots)."""
    s: dict[str, float] = {"members": fcst.shape[1], "days": fcst.shape[0]}
    x: dict = {}
    fl, yl = M.land(fcst, mask), M.land(obs, mask)

    # accuracy + probabilistic
    s.update(M.accuracy(fl, yl))
    crps = M.crps_ensemble(fl, yl)
    s["crps"] = crps.mean().item()
    x["crps_daily"] = crps.mean(1).tolist()  # for paired bootstrap comparisons
    s.update(M.spread_skill(fl, yl))
    if fcst.shape[1] > 1:
        rh = M.rank_histogram(fl, yl)
        x["rank_hist"] = rh.tolist()
        s["rank_flatness"] = M.rank_flatness(rh)

    # extremes
    for thr in THRESHOLDS:
        tag = f"{thr:g}mm"
        p, o = M.event_probability(fl, thr), (yl >= thr).float()
        b = M.brier(p, o)
        s[f"brier_{tag}"], s[f"bss_sample_{tag}"], s[f"base_rate_{tag}"] = b["brier"], b["bss_vs_sample_clim"], b["base_rate"]
        s[f"auc_{tag}"] = M.roc_auc(p, o)
        for k, v in M.contingency(p, o).items():
            s[f"{k}_{tag}"] = v
        x[f"reliability_{tag}"] = M.reliability(p, o)
    del fl

    # spatial: FSS (mean over members) and PSD on the largest all-land rectangle
    mask_np = mask.cpu().numpy()
    rs, cs = M.largest_land_rectangle(mask_np)
    x["psd_box"] = [rs.start, rs.stop, cs.start, cs.stop]
    wl, psd_o = M.radial_psd(obs[:, rs, cs])
    psd_f = np.mean([M.radial_psd(fcst[:, m, rs, cs])[1] for m in range(fcst.shape[1])], axis=0)
    x["psd"] = {"wavelength_km": wl.tolist(), "obs": psd_o.tolist(), "fcst": psd_f.tolist()}
    small = wl < 200
    lr = np.log10(np.maximum(psd_f[small], 1e-12) / np.maximum(psd_o[small], 1e-12))
    s["psd_logratio_lt200km"] = float(lr.mean())  # < 0: too smooth; > 0: too noisy
    s["psd_abs_logratio_lt200km"] = float(np.abs(lr).mean())
    for thr in FSS_THRESHOLDS:
        for n in FSS_WINDOWS:
            vals = []
            for m in range(fcst.shape[1]):
                num = den = 0.0
                for i in range(0, fcst.shape[0], CHUNK):
                    v = M.fss(fcst[i:i + CHUNK, m], obs[i:i + CHUNK], mask, thr, n)
                    w = min(CHUNK, fcst.shape[0] - i)
                    num, den = num + v * w, den + w
                vals.append(num / den)
            s[f"fss_{thr:g}mm_{round(n * M.KM_PER_CELL)}km"] = float(np.nanmean(vals))

    # climate statistics + QQ (first CLIMATE_MEMBERS members)
    mm = min(fcst.shape[1], CLIMATE_MEMBERS)
    co = M.climate_stats(yl, r95_thr)
    per_member = [M.climate_stats(M.land(fcst[:, m], mask), r95_thr) for m in range(mm)]
    for k in co:
        cf = torch.stack([pm[k] for pm in per_member]).mean(0)
        s[f"{k}_bias"] = (cf - co[k]).mean().item()
        s[f"{k}_mae"] = (cf - co[k]).abs().mean().item()
    qo = M.quantiles_sorted(yl, list(QQ_LEVELS))
    qf = M.quantiles_sorted(M.land(fcst[:, :mm], mask), list(QQ_LEVELS))
    x["qq"] = {"levels": list(QQ_LEVELS), "obs": qo, "fcst": qf}
    s["q99_ratio"] = qf[3] / qo[3]
    s["q999_ratio"] = qf[4] / qo[4]
    return s, x
