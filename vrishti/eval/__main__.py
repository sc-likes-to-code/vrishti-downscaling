"""Evaluate baselines (and later models) on a split, on the GPU.

  python -m vrishti.eval --model bcsd               # validation split (default)
  python -m vrishti.eval --model all
  python -m vrishti.eval --model all --split test --final   # test set: only when everything is frozen

Writes results/metrics/<split>_<model>.json and results/metrics_<split>.csv; prints a metric table.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import pandas as pd
import torch

from vrishti import ROOT, data
from vrishti.device import get_device, peak_memory_gib
from vrishti.eval import baselines, forecasts
from vrishti.eval.evaluate import evaluate, train_r95_threshold

TABLE_ROWS = [
    "rmse", "mae", "bias", "crps", "crpss_vs_clim_ens", "spread_skill", "rank_flatness",
    "brier_64.5mm", "bss_vs_clim_ens_64.5mm", "auc_64.5mm", "pod_64.5mm", "far_64.5mm", "csi_64.5mm",
    "brier_115.6mm", "auc_115.6mm", "csi_115.6mm",
    "psd_logratio_lt200km", "fss_10mm_28km", "fss_10mm_139km", "fss_64.5mm_28km", "fss_64.5mm_194km",
    "wet_freq_bias", "season_total_bias", "r95p_bias", "dry_spell_bias", "q99_ratio", "q999_ratio",
    "gpu_peak_gib", "seconds",
]


def save_outputs(fc: torch.Tensor, mask: torch.Tensor, days, path) -> None:
    """Plan §4 retention: keep 4 members and p10/p50/p90, land cells only, float16."""
    import numpy as np

    fl = fc[:, :, mask]
    srt = fl.sort(dim=1).values  # torch.quantile has an input-size limit; interpolate on the sorted members
    m = srt.shape[1]
    q = []
    for p in (0.1, 0.5, 0.9):
        pos = p * (m - 1)
        lo, hi = int(pos), min(int(pos) + 1, m - 1)
        q.append(srt[:, lo] + (pos - lo) * (srt[:, hi] - srt[:, lo]))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, members=fl[:, :4].half().cpu().numpy(), p10=q[0].half().cpu().numpy(),
                        p50=q[1].half().cpu().numpy(), p90=q[2].half().cpu().numpy(),
                        mask=mask.cpu().numpy(), days=np.array(days.strftime("%Y-%m-%d")))
    print(f"  saved {path.name} ({path.stat().st_size / 1e6:.0f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m vrishti.eval")
    ap.add_argument("--model", default="all", help=f"one of {forecasts.ALL}, 'all' (baselines) or comma-separated")
    ap.add_argument("--split", default="val", choices=["val", "test", "fresh"])
    ap.add_argument("--final", action="store_true", help="required to touch a test split")
    ap.add_argument("--sampler", default="", help="diffusion overrides, e.g. steps=32,s_churn=10")
    ap.add_argument("--tag", default="", help="suffix for the result column/file, e.g. churn10")
    ap.add_argument("--save-outputs", action="store_true",
                    help="save 4 members + p10/p50/p90 (land cells, float16) to outputs/<split>_<model>.npz")
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results", help="where metric files are written")
    args = ap.parse_args()
    if args.split in ("test", "fresh") and not args.final:
        sys.exit("Refusing to evaluate on a test split without --final (plan §2.5: test is touched once).")

    dev = get_device()
    sampler = {k: float(v) for k, v in (kv.split("=") for kv in args.sampler.split(",") if kv)}
    models = list(baselines.BASELINES) if args.model == "all" else args.model.split(",")
    if "clim_ens" not in models:  # reference for skill scores
        models = ["clim_ens", *models]

    obs_np, days = data.imd(args.split)
    obs = torch.from_numpy(obs_np).to(dev)
    mask = torch.from_numpy(data.land_mask()).to(dev)
    r95 = train_r95_threshold(dev)

    out_dir = args.results_dir / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = {}
    for name in models:
        torch.cuda.reset_peak_memory_stats(dev) if dev.type == "cuda" else None
        t0 = time.time()
        fc = forecasts.build(name, args.split, days, dev, sampler=sampler if name.startswith("diffusion") else None)
        label = f"{name}_{args.tag}" if args.tag and name.startswith("diffusion") else name
        if args.save_outputs:
            save_outputs(fc, mask, days, ROOT / "outputs" / f"{args.split}_{label}.npz")
        summ, extras = evaluate(fc, obs, mask, r95)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        summ["gpu_peak_gib"] = peak_memory_gib(dev)
        summ["seconds"] = time.time() - t0
        del fc
        torch.cuda.empty_cache() if dev.type == "cuda" else None
        summ["sampler"] = json.dumps(sampler) if name.startswith("diffusion") else ""
        rows[label] = summ
        (out_dir / f"{args.split}_{label}.json").write_text(json.dumps({"summary": summ, "extras": extras}, indent=1))
        print(f"  {label:<10} done in {summ['seconds']:.0f}s, peak GPU {summ['gpu_peak_gib']:.2f} GiB", flush=True)

    ref = rows["clim_ens"]
    for r in rows.values():
        r["crpss_vs_clim_ens"] = 1 - r["crps"] / ref["crps"]
        r["bss_vs_clim_ens_64.5mm"] = 1 - r["brier_64.5mm"] / ref["brier_64.5mm"]

    df = pd.DataFrame(rows)
    csv = args.results_dir / f"metrics_{args.split}.csv"
    if csv.exists():
        old = pd.read_csv(csv, index_col=0)  # the text 'sampler' row makes every column str: coerce the rest back
        num = old.drop(index="sampler", errors="ignore").apply(pd.to_numeric, errors="coerce")
        old = pd.concat([num, old.loc[["sampler"]]]) if "sampler" in old.index else num
        df = pd.concat([old.drop(columns=[c for c in df.columns if c in old.columns]), df], axis=1)
    df.to_csv(csv)
    shown = df.loc[[r for r in TABLE_ROWS if r in df.index]].apply(pd.to_numeric, errors="coerce")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(f"\n=== {args.split} ({len(days)} days, land cells only, mm/day) ===")
        print(shown.map(lambda v: "nan" if isinstance(v, float) and math.isnan(v) else f"{v:.4g}"))


if __name__ == "__main__":
    main()
