"""Stage 2: train the EDM residual diffusion model on the GPU (plan §5.5).

  python -m vrishti.train_diffusion            # full run; resumes from checkpoints/diffusion/last.pt
  python -m vrishti.train_diffusion --smoke    # 40 micro-steps + a tiny sampling check; writes runs/diffusion/smoke.png

r = y - mu(x) in transformed space, mu from the frozen Stage 1 U-Net (computed once, kept on the GPU).
Model selection on validation CRPS (mm/day) of 8-member EMA ensembles on every 5th validation day.
Checkpoints: checkpoints/diffusion/last.pt (resumable, deleted when finished), best_ema_fp16.pt.
"""

from __future__ import annotations

import argparse
import copy
import csv
import math
import sys
import time

import torch

from vrishti import ROOT
from vrishti.config import load_config
from vrishti.dataset import GPUSplit
from vrishti.device import get_device, peak_memory_gib
from vrishti.eval.forecasts import load_regressor
from vrishti.eval.metrics import crps_ensemble
from vrishti.models.edm import ResidualDenoiser, edm_loss
from vrishti.models.unet import n_params
from vrishti.sample import ensemble_mm
from vrishti.train_unet import predict_z, set_seed

sys.path.insert(0, str(ROOT / "scripts"))
from check_budget import enforce


def build_model(cfg: dict, sigma_data: float) -> ResidualDenoiser:
    m = cfg["model"]
    return ResidualDenoiser(sigma_data, ctx_ch=m["ctx_ch"], emb_dim=m["emb_dim"], dropout=m["dropout"],
                            chans=tuple(m["chans"]), n_res=m["n_res"], attn_levels=tuple(m["attn_levels"]))


def val_crps(model, val: GPUSplit, mu_val: torch.Tensor, cfg: dict, seed: int = 123) -> dict[str, float]:
    tc, ec = cfg["train"], cfg["edm"]
    days = torch.arange(0, len(val), tc["eval_day_stride"], device=val.dev)
    ens = ensemble_mm(model, val, mu_val, days, tc["eval_members"], ec["steps"], ec["sigma_min"],
                      ec["sigma_max"], seed=seed, bf16=tc["bf16"])
    fl = ens[:, :, val.mask]
    yl = val.obs_mm[days][:, val.mask]
    mu_mm = val.tt.inverse(mu_val[days])[:, val.mask]
    rmse = (fl.mean(1) - yl).pow(2).mean().sqrt()
    spread = fl.var(1).mean().sqrt() * math.sqrt((fl.shape[1] + 1) / fl.shape[1])
    return {"crps": crps_ensemble(fl, yl).mean().item(), "mu_mae": (mu_mm - yl).abs().mean().item(),
            "spread_skill": (spread / rmse).item()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/diffusion.yaml"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    tc, ec = cfg["train"], cfg["edm"]
    enforce(quiet=True)
    dev = get_device()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    set_seed(cfg["seed"])

    # frozen Stage 1: mu for train and val, computed once and kept on the GPU
    unet, uck = load_regressor(dev, ROOT / cfg["unet_checkpoint"])
    stats = uck["norm_stats"]
    # input ablations follow the Stage 1 model they were trained with; `direct` is diffusion-only (D018)
    ab = {**(uck["config"].get("ablation") or {}), **(cfg.get("ablation") or {})}
    cfg["ablation"] = ab
    train, val = GPUSplit("train", dev, stats, ablation=ab), GPUSplit("val", dev, stats, ablation=ab)
    if ab.get("direct"):  # ablation 1: no Stage 1 mean, the diffusion model generates the whole field
        mu_train, mu_val = torch.zeros_like(train.target), torch.zeros(len(val), *train.target.shape[1:], device=dev)
    else:
        mu_train, mu_val = predict_z(unet, train), predict_z(unet, val)
    if ab:
        print(f"ablation: {ab}", flush=True)
    del unet
    torch.cuda.empty_cache()
    resid = torch.where(train.mask, train.target - mu_train, 0.0)
    sigma_data = resid[:, train.mask].std().item()
    print(f"residual sigma_data = {sigma_data:.4f} (transformed units); GPU mem "
          f"{torch.cuda.memory_allocated(dev) / 2**30:.2f} GiB", flush=True)

    model = build_model(cfg, sigma_data).to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    print(f"ResidualDenoiser: {n_params(model) / 1e6:.1f}M parameters", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])

    def lr_at(step: int) -> float:
        if step < tc["warmup_steps"]:
            return (step + 1) / tc["warmup_steps"]
        p = (step - tc["warmup_steps"]) / max(1, tc["total_steps"] - tc["warmup_steps"])
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    ck_dir, run_dir = ROOT / "checkpoints" / cfg["name"], ROOT / "runs" / cfg["name"]
    last_path, best_path = ck_dir / "last.pt", ck_dir / "best_ema_fp16.pt"
    state = {"step": 0, "best": float("inf"), "best_step": -1, "evals_since_best": 0}
    if last_path.exists() and not args.smoke:
        ck = torch.load(last_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        state = ck["state"]
        torch.cuda.set_rng_state(ck["rng_cuda"].cpu())  # map_location moved it to the GPU
        print(f"resumed at step {state['step']} (best val CRPS {state['best']:.3f} @ {state['best_step']})")

    ck_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    if not args.smoke:
        log_path = run_dir / "log.csv"
        new_log = not log_path.exists()
        logf = log_path.open("a", newline="")
        log = csv.writer(logf)
        if new_log:
            log.writerow(["step", "loss", "val_crps", "val_mu_mae", "val_spread_skill", "lr", "minutes", "gpu_peak_gib"])

    def save_last():
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "state": state, "config": cfg, "sigma_data": sigma_data,
                    "rng_cuda": torch.cuda.get_rng_state()}, last_path)

    g = torch.Generator(device=dev).manual_seed(cfg["seed"] + state["step"])
    torch.cuda.reset_peak_memory_stats(dev)
    started = time.time()
    run_loss, t_log = [], time.time()
    n_micro = 40 if args.smoke else None
    micro = 0
    stop_at = min(tc["total_steps"], tc.get("max_steps", tc["total_steps"]))  # ablations: same LR schedule, capped
    while state["step"] < stop_at:
        model.train()
        opt.zero_grad(set_to_none=True)
        for _ in range(tc["accum"]):
            idx = torch.randint(0, len(train), (tc["batch_size"],), device=dev, generator=g)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tc["bf16"]):
                cond = model.encode(train.inputs[idx], train.static_batch(idx), mu_train[idx])
                loss = edm_loss(model, resid[idx], cond, train.mask, ec["p_mean"], ec["p_std"], g)
            (loss / tc["accum"]).backward()
            run_loss.append(loss.detach())
            micro += 1
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
        opt.step()
        sched.step()
        with torch.no_grad():
            d = min(tc["ema_decay"], (1 + state["step"]) / (10 + state["step"]))
            for pe, pm in zip(ema.parameters(), model.parameters(), strict=True):
                pe.lerp_(pm, 1 - d)
        state["step"] += 1

        if args.smoke and micro == 10:
            torch.cuda.synchronize(dev)
            t_warm = time.time()
        if args.smoke and micro >= n_micro:
            torch.cuda.synchronize(dev)
            it_s = (micro - 10) / (time.time() - t_warm)
            hours = tc["total_steps"] * tc["accum"] / it_s / 3600
            print(f"smoke: loss {torch.stack(run_loss).mean().item():.3f}, {it_s:.2f} micro-steps/s, "
                  f"~{hours:.1f} h for {tc['total_steps']} optimiser steps; peak GPU {peak_memory_gib(dev):.2f} GiB")
            t1 = time.time()
            ens = ensemble_mm(ema, val, mu_val, torch.arange(0, 8, device=dev), 4, ec["steps"],
                              ec["sigma_min"], ec["sigma_max"], bf16=tc["bf16"])
            torch.cuda.synchronize(dev)
            sec_per_member_day = (time.time() - t1) / 32
            print(f"smoke: sampling {sec_per_member_day:.2f} s per member-day ({ec['steps']} Heun steps) -> "
                  f"val selection eval ~{sec_per_member_day * tc['eval_members'] * len(val) / tc['eval_day_stride'] / 60:.0f} min, "
                  f"full val 16 members ~{sec_per_member_day * 16 * len(val) / 60:.0f} min; "
                  f"peak GPU {peak_memory_gib(dev):.2f} GiB; finite={bool(torch.isfinite(ens[:, :, val.mask]).all())}")
            return

        if state["step"] % tc.get("save_every", 1000) == 0:
            save_last()  # cheap insurance: a killed run loses at most save_every steps
        if state["step"] % 500 == 0:
            ml = torch.stack(run_loss).mean().item()
            run_loss = []
            print(f"step {state['step']:6d}  loss {ml:.4f}  lr {sched.get_last_lr()[0]:.2e}  "
                  f"{(time.time() - t_log) / 500 * 1000:.0f} ms/step  peak {peak_memory_gib(dev):.2f} GiB", flush=True)
            t_log = time.time()
            if state["step"] % tc["eval_every"] == 0 or state["step"] == stop_at:
                te = time.time()
                v = val_crps(ema, val, mu_val, cfg)
                improved = v["crps"] < state["best"]
                if improved:
                    state.update(best=v["crps"], best_step=state["step"], evals_since_best=0)
                    torch.save({"model": {k: t.half() for k, t in ema.state_dict().items()}, "config": cfg,
                                "sigma_data": sigma_data, "norm_stats": stats, "step": state["step"],
                                "val_crps": v["crps"]}, best_path)
                else:
                    state["evals_since_best"] += 1
                print(f"  eval: val CRPS {v['crps']:.3f} (mu MAE {v['mu_mae']:.3f}), spread-skill "
                      f"{v['spread_skill']:.2f}{'  * best' if improved else ''}  [{time.time() - te:.0f}s]", flush=True)
                log.writerow([state["step"], f"{ml:.5f}", f"{v['crps']:.4f}", f"{v['mu_mae']:.4f}",
                              f"{v['spread_skill']:.3f}", f"{sched.get_last_lr()[0]:.3e}",
                              f"{(time.time() - started) / 60:.1f}", f"{peak_memory_gib(dev):.2f}"])
                logf.flush()
                save_last()
                if state["evals_since_best"] >= tc["patience_evals"]:
                    print(f"early stop: no val CRPS improvement for {tc['patience_evals']} evaluations")
                    break
            if (time.time() - started) / 60 > tc["max_minutes"]:
                save_last()
                print(f"time limit {tc['max_minutes']} min reached; rerun to resume")
                logf.close()
                return

    logf.close()
    last_path.unlink(missing_ok=True)
    print(f"done: best val CRPS {state['best']:.3f} at step {state['best_step']}; peak GPU "
          f"{peak_memory_gib(dev):.2f} GiB; {best_path}")
    enforce()


if __name__ == "__main__":
    main()
