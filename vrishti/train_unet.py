"""Stage 1: train the deterministic U-Net on the GPU (plan §5.4).

  python -m vrishti.train_unet                      # full run (resumes from checkpoints/unet/last.pt)
  python -m vrishti.train_unet --smoke              # 30 steps: speed + peak memory check, writes nothing

Masked MSE on log1p-standardised rain (land cells only), AdamW + warmup/cosine, bf16 autocast, EMA.
Model selection on validation RMSE (mm/day) of the EMA weights. Checkpoints (retention, plan §4):
  checkpoints/unet/last.pt            resumable (weights, EMA, optimiser, scheduler), deleted when the run finishes
  checkpoints/unet/best_ema_fp16.pt   best EMA weights in fp16 + config
Logs: runs/unet/log.csv
"""

from __future__ import annotations

import argparse
import copy
import csv
import math
import random
import sys
import time

import numpy as np
import torch

from vrishti import ROOT
from vrishti.config import load_config
from vrishti.dataset import GPUSplit, ablation_stats, load_norm_stats
from vrishti.device import get_device, peak_memory_gib
from vrishti.models.unet import Regressor, n_params

sys.path.insert(0, str(ROOT / "scripts"))
from check_budget import enforce


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(cfg: dict) -> Regressor:
    m = cfg["model"]
    return Regressor(ctx_ch=m["ctx_ch"], dropout=m["dropout"], chans=tuple(m["chans"]), n_res=m["n_res"],
                     attn_levels=tuple(m["attn_levels"]))


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return ((pred - target) ** 2 * mask).sum() / (mask.sum() * pred.shape[0])


@torch.no_grad()
def predict_z(model: Regressor, split: GPUSplit, bf16: bool = True, batch: int = 32) -> torch.Tensor:
    """(T, 136, 136) prediction in transformed (log1p-standardised) space."""
    model.eval()
    out = []
    for i in range(0, len(split), batch):
        idx = torch.arange(i, min(i + batch, len(split)), device=split.dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and split.dev.type == "cuda"):
            z = model(split.inputs[idx], split.static_batch(idx))
        out.append(z.float())
    return torch.cat(out)


@torch.no_grad()
def predict_mm(model: Regressor, split: GPUSplit, bf16: bool = True, batch: int = 32) -> torch.Tensor:
    """(T, 136, 136) rain in mm/day, NaN off land."""
    y = split.tt.inverse(predict_z(model, split, bf16, batch))
    return torch.where(split.mask, y, torch.full_like(y, float("nan")))


@torch.no_grad()
def val_rmse(model: Regressor, split: GPUSplit, bf16: bool) -> float:
    y = predict_mm(model, split, bf16)
    return (y[:, split.mask] - split.obs_mm[:, split.mask]).pow(2).mean().sqrt().item()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/unet.yaml"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    tc = cfg["train"]
    enforce(quiet=True)
    dev = get_device()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    set_seed(cfg["seed"])

    ab = cfg.get("ablation") or {}
    stats = ablation_stats(load_norm_stats(), ab)
    t0 = time.time()
    train = GPUSplit("train", dev, stats, ablation=ab)
    val = GPUSplit("val", dev, stats, ablation=ab)
    if ab:
        print(f"ablation: {ab}", flush=True)
    print(f"data on GPU in {time.time() - t0:.0f}s: train {len(train)}, val {len(val)} days; "
          f"GPU mem {torch.cuda.memory_allocated(dev) / 2**30:.2f} GiB", flush=True)

    model = build_model(cfg).to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    print(f"Regressor: {n_params(model) / 1e6:.1f}M parameters", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    steps_per_epoch = len(train) // tc["batch_size"]
    total = steps_per_epoch * tc["epochs"]

    def lr_at(step: int) -> float:
        if step < tc["warmup_steps"]:
            return (step + 1) / tc["warmup_steps"]
        p = (step - tc["warmup_steps"]) / max(1, total - tc["warmup_steps"])
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    ck_dir = ROOT / "checkpoints" / cfg["name"]
    run_dir = ROOT / "runs" / cfg["name"]
    last_path, best_path = ck_dir / "last.pt", ck_dir / "best_ema_fp16.pt"
    state = {"epoch": 0, "step": 0, "best": float("inf"), "best_epoch": -1}
    if last_path.exists() and not args.smoke:
        ck = torch.load(last_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        state = ck["state"]
        torch.set_rng_state(ck["rng_cpu"].cpu())
        torch.cuda.set_rng_state(ck["rng_cuda"].cpu())  # map_location moved it to the GPU
        print(f"resumed from epoch {state['epoch']} (best val RMSE {state['best']:.3f} @ {state['best_epoch']})")

    if not args.smoke:
        ck_dir.mkdir(parents=True, exist_ok=True)
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "log.csv"
        new_log = not log_path.exists()
        logf = log_path.open("a", newline="")
        log = csv.writer(logf)
        if new_log:
            log.writerow(["epoch", "step", "train_loss", "val_rmse_ema", "lr", "epoch_s", "gpu_peak_gib"])

    torch.cuda.reset_peak_memory_stats(dev)
    started = time.time()
    g = torch.Generator(device=dev).manual_seed(cfg["seed"] + state["epoch"])
    while state["epoch"] < tc["epochs"]:
        model.train()
        te = time.time()
        perm = torch.randperm(len(train), device=dev, generator=g)
        losses = []
        n_steps = 30 if args.smoke else steps_per_epoch
        for s in range(n_steps):
            idx = perm[s * tc["batch_size"]:(s + 1) * tc["batch_size"]]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tc["bf16"]):
                pred = model(train.inputs[idx], train.static_batch(idx))
            loss = masked_mse(pred.float(), train.target[idx], train.mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            opt.step()
            sched.step()
            with torch.no_grad():
                d = min(tc["ema_decay"], (1 + state["step"]) / (10 + state["step"]))
                for pe, pm in zip(ema.parameters(), model.parameters(), strict=True):
                    pe.lerp_(pm, 1 - d)
            state["step"] += 1
            losses.append(loss.detach())
            if args.smoke and s == 4:
                torch.cuda.synchronize(dev)
                t_warm = time.time()
        if args.smoke:
            torch.cuda.synchronize(dev)
            it_s = (n_steps - 5) / (time.time() - t_warm)
            print(f"smoke: loss {torch.stack(losses).mean().item():.4f}, {it_s:.2f} it/s "
                  f"(~{steps_per_epoch / it_s:.0f} s/epoch, ~{tc['epochs'] * steps_per_epoch / it_s / 3600:.1f} h "
                  f"for {tc['epochs']} epochs), peak GPU {peak_memory_gib(dev):.2f} GiB")
            r = val_rmse(ema, val, tc["bf16"])
            print(f"smoke: val RMSE (EMA, untrained) {r:.2f} mm/day; peak GPU incl. eval {peak_memory_gib(dev):.2f} GiB")
            return

        state["epoch"] += 1
        tl = torch.stack(losses).mean().item()
        vr = float("nan")
        if state["epoch"] % tc["eval_every"] == 0 or state["epoch"] == tc["epochs"]:
            vr = val_rmse(ema, val, tc["bf16"])
            if vr < state["best"]:
                state["best"], state["best_epoch"] = vr, state["epoch"]
                torch.save({"model": {k: v.half() for k, v in ema.state_dict().items()}, "config": cfg,
                            "norm_stats": stats, "epoch": state["epoch"], "val_rmse": vr}, best_path)
        log.writerow([state["epoch"], state["step"], f"{tl:.5f}", f"{vr:.4f}", f"{sched.get_last_lr()[0]:.3e}",
                      f"{time.time() - te:.1f}", f"{peak_memory_gib(dev):.2f}"])
        logf.flush()
        print(f"epoch {state['epoch']:3d}  loss {tl:.4f}  val_rmse {vr:7.3f}  best {state['best']:.3f}"
              f"@{state['best_epoch']}  {time.time() - te:.0f}s  peak {peak_memory_gib(dev):.2f} GiB", flush=True)
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "state": state, "config": cfg,
                    "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()}, last_path)

        stop_patience = state["epoch"] - state["best_epoch"] >= tc["patience"]
        stop_time = (time.time() - started) / 60 > tc["max_minutes"]
        if stop_patience:
            print(f"early stop: no val improvement for {tc['patience']} epochs")
            break
        if stop_time:
            print(f"time limit {tc['max_minutes']} min reached; rerun to resume")
            logf.close()
            return

    logf.close()
    last_path.unlink(missing_ok=True)  # retention: finished runs keep only best_ema_fp16.pt
    print(f"done: best val RMSE {state['best']:.3f} mm/day at epoch {state['best_epoch']}; "
          f"peak GPU {peak_memory_gib(dev):.2f} GiB; {best_path}")
    enforce()


if __name__ == "__main__":
    main()
