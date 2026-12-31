# Compute Log

Measured, not estimated. Hardware: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB), 16 GB RAM, Windows 11.

## Data pipeline

| Date | Step | Network transferred | Wall-clock | Disk written | Notes |
|---|---|---|---|---|---|
| 2026-12-08 | IMD 1981–2022 | ~1 GB (42 × ~25 MB) | ~10 min (10–20 s/year) | 31 MB | no retries needed |
| 2026-12-08 | ERA5 1981–2022, 8 vars | ~400 MB/year | ~39 s/year on the final run (the first trial year took ~11 min on a slower connection); ~30 min total | 528 MB (12.6 MB/year) | float32 compresses poorly; data total ≈ 560 MB vs 0.5 GB target, fine within the 5 GB cap |
| 2026-12-10 | ERA5 2023–2025 (ARCO, 0.25° regridded) | not measured | ~95 min (~30 min/year) | — | 24 parallel readers |
| 2026-12-08 | Static fields | ~10 MB | < 1 min | 122 KB | |

## Training and inference

| Date | Run | Params | Batch | Peak GPU mem (`max_memory_allocated`) | Iters / epochs | Wall-clock | Checkpoint size |
|---|---|---|---|---|---|---|---|
| 2026-12-08 | Eval: clim_mean, val | — | — | 0.36 GiB | — | 1 s | — |
| 2026-12-08 | Eval: clim_ens (30 members), val | — | — | 2.68 GiB | — | 2 s | — |
| 2026-12-08 | Eval: bilinear, val | — | — | 0.22 GiB | — | 1 s | — |
| 2026-12-08 | Eval: bcsd (fit on train + apply), val | — | — | 0.88 GiB | — | 1 s | — |
| 2026-12-08 | U-Net smoke, batch 16, bf16 | 25.2M | 16 | 7.89 GiB (spills to system RAM) | 30 steps | 0.59 it/s | — |
| 2026-12-08 | U-Net smoke, batch 8, bf16 | 25.2M | 8 | 4.81 GiB | 30 steps | 3.87 it/s | — |
| 2026-12-08 | U-Net smoke, batch 4, bf16 | 25.2M | 4 | 3.23 GiB | 30 steps | 7.52 it/s | — |
| 2026-12-08 | U-Net full run | 25.2M | 8 | 4.81 GiB | 36 epochs × 457 steps (early stop; best @ 16) | ~75 min (~2 min/epoch, 96–97% GPU util, 70 °C) | best_ema_fp16.pt 48 MB |
| 2026-12-08 | Eval: unet, val | 25.2M | 32 | 2.01 GiB | — | 8 s | — |
| 2026-12-08 | Diffusion smoke, batch 8 × accum 2, bf16 | 27.4M | 8 (eff. 16) | 5.81 GiB | 40 micro-steps | 3.76 micro-steps/s | — |
| 2026-12-08 | Heun sampling, 18 steps, sampler batch 16 / 32 / 64 / 96 | 27.4M | — | 1.20 / 2.11 / 4.46 / 6.11 GiB | — | 0.38 / 0.39 / 0.60 / 0.73 s per member-day | — |
| 2026-12-08 | Diffusion full run | 27.4M | 8 (eff. 16) | 5.81 GiB | 25k optimiser steps (early stop; best @ 5k, D014) | ~5 h (662 ms/step + ~6 min per eval) | best_ema_fp16.pt 52 MB |
| 2026-12-09 | Eval: diffusion, test primary (16 members, 854 days) | 27.4M | — | 2.34 GiB | — | 5,300 s (88 min) | — |
| 2026-12-09 | Eval: diffusion_noise122, test secondary | 27.4M | — | 2.34 GiB | — | 5,296 s (88 min) | — |
| 2026-12-09 | Phase 6: sampling ablations, val | 27.4M | — | — | — | 75 min | — |
| 2026-12-09 | Phase 6: direct diffusion | 27.4M | 8 (eff. 16) | 5.81 GiB | 20k optimiser steps (cap) | 204 min | 52 MB |
| 2026-12-09 | Phase 6: U-Net × 3 (no static / no flux / fourth-root) | 25.2M | 8 | 4.81 GiB | early stop | 71 / 83 / 74 min | 48 MB each |
| 2026-12-09 | Phase 6: diffusion × 3 (same variants) | 27.4M | 8 (eff. 16) | 5.81 GiB | 15k optimiser steps each (early stop) | 156 / 157 / 156 min | 52 MB each |
| 2026-12-10 | Phase 6: full val scoring × 4 | 27.4M | — | 2.06 GiB | — | 64 min each | — |
| 2026-12-10 | Phase 7: clean-clone `reproduce.py`, val | 27.4M | — | 2.06 GiB (baselines 2.68) | — | 64 min | — |
| 2026-12-10 | Phase 7: demo, one day, 16 members | 27.4M | — | 1.23 GiB (18 steps) | — | ~7 s (18 steps); under ~5 s (12 steps) | — |
| 2026-12-10 | Phase 8: fresh test, 366 days, 18 steps, × 2 models | 27.4M | — | 2.00 GiB | — | 38 min each | — |
| 2026-12-11 | Phase 8: final model, clone `reproduce.py`, val | 27.4M | — | 2.06 GiB (baselines 2.68) | — | 64 min | — |
| 2026-12-10 | Phase 8: fresh test, 12 steps, × 2 models | 27.4M | — | 2.00 GiB | — | 25 min each | — |

## Disk usage snapshots (`python scripts/check_budget.py`)

| Date | Project size | Notes |
|---|---|---|
| 2026-12-08 | ~0.03 MB | Plan + scaffold only |
| 2026-12-08 | 585 MB | End of Phase 1: data 560 MB, notebook 0.65 MB, rest code/docs |
| 2026-12-09 | 865 MB | End of Phase 5: + checkpoints (U-Net 48 MB, diffusion 52 MB) and saved test outputs |
| 2026-12-10 | 1,237 MB | End of Phase 6: + checkpoints for the four retrained ablations |
| 2026-12-10 | 1,379 MB | After the fresh test: + 2023–2025 data and saved outputs |
