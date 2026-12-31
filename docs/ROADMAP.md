# Vrishti — Roadmap and Progress Tracker

Source of truth for *what* to build: [`rainfall-downscaling-plan.md`](rainfall-downscaling-plan.md).
This file tracks *where we are*. Update the checkboxes and the status line as work lands.

**Current phase:** Phase 3 complete → Phase 4 (residual diffusion) in progress
**Last updated:** 2026-12-08

Legend: `[ ]` todo · `[~]` in progress · `[x]` done · `[-]` dropped (say why in DECISIONS.md)

---

## Phase 1 — Data pipeline and EDA (Week 1)

Exit criteria: `data/` holds `imd_jjas.zarr`, `era5_jjas.zarr`, `static.npz` (≤ 0.5 GB total);
`notebooks/01_eda.ipynb` renders; `docs/DATA_CARD.md` records sources, grids, alignment choice, known issues.

- [x] Planning/documentation scaffold (`docs/`, README, CLAUDE.md)
- [x] Repo skeleton (§9 layout), `.gitignore`, `requirements.txt`, `pyproject.toml`
- [x] Python env outside project folder (`E:\venvs\vrishti`)
- [x] `vrishti/grids.py` — single source of truth for target/coarse/static grids
- [x] `scripts/check_budget.py` — 4.8 GB alarm, 5.0 GB cap (raised from 3 GB, D009)
- [x] `scripts/get_imd.py` — per-year download → pad to 136² → float16 zarr, temp dir deleted
- [x] `scripts/get_era5.py` — streamed, cropped, 6-hourly, 8 surface/column vars, resumable per year, NaN guard
- [x] `scripts/get_static.py` — orography, orography std, land-sea mask → `data/static.npz` (122 KB)
- [x] Full IMD download 1981–2022 (31 MB, 5,124 days, 4,964 land cells, no missing)
- [x] Full ERA5 stream 1981–2022 (528 MB, 21,000 steps, 0 NaNs; ~39 s/year → ~30 min)
- [x] Time-alignment study on 1981–2010: ERA5 24 h ending **06 UTC day d** (per-cell r 0.591), frozen as D008
- [x] Data-quality checks (§3.4.2–5): mask stable, no missing data, distribution, bias map (ERA5 > 10 mm/day too dry on the Western Ghats)
- [x] `notebooks/01_eda.ipynb` executed, 0 errors (statics, QC report, distribution, bias maps, alignment, Kerala 2018)
- [x] Unit tests: grids, padding, coarse-graining, 24 h window (9 passing)
- [x] Literature check → `docs/RELATED.md` (angle stands; read rs-10772032 in full as a follow-up)
- [x] Data card complete
- [x] Found + fixed: WB2 (lon, lat) layout (D006); MVIMD and dewpoint all-NaN → `total_column_water` (D005); Mawsynram 979 mm is real

## Phase 2 — Evaluation harness and baselines (Week 2)

Exit: `python -m vrishti.eval --model bcsd` prints the full metric table; tests pass. **Met 2026-12-08.**

- [x] GPU-first policy: CUDA torch 2.11+cu128, `vrishti/device.py` raises if CUDA is missing (D010)
- [x] Disk cap raised to 5 GB (D009)
- [x] `vrishti/data.py`: splits, land mask, ERA5 aligned to IMD days (D008)
- [x] `vrishti/eval/metrics.py` (torch, GPU): RMSE/MAE/bias, fair CRPS, spread–skill, rank histogram
- [x] Brier + reliability at 64.5 / 115.6 mm, ROC-AUC, POD/FAR/CSI
- [x] Radially averaged PSD (largest all-land box), FSS at 28–194 km for 10 and 64.5 mm
- [x] Climate stats: wet-day freq, JJAS total, R95p, dry-spell length, QQ
- [x] Tests incl. CRPS vs closed-form Gaussian case (22 passing, on GPU)
- [x] Baselines B0 (clim mean + 30-member clim ensemble), B1 (bilinear), B2 (BCSD-style quantile mapping), on GPU (D011)
- [x] Validation metrics for all baselines → `results/metrics_val.csv`, `results/metrics/val_*.json`
- [x] Pre-registered success targets frozen (`docs/SUCCESS_TARGETS.md`)
- [x] `--final` guard: the test split cannot be scored by accident

## Phase 3 — Stage 1 deterministic U-Net (Week 3)

Exit: U-Net beats BCSD on RMSE; peak GPU memory logged; `best_ema_fp16.pt` saved. **Met 2026-12-08** (val RMSE 12.46 vs BCSD 15.28 and bilinear 13.47).

- [x] PyTorch + CUDA installed in venv (done in Phase 2)
- [x] `vrishti/dataset.py`: whole splits on the GPU, log1p transform, train-only normalisation (`data/norm_stats.json`)
- [x] Context encoder (31² → exact 136² target coords) + U-Net 64-128-256-256, attention at 17² (25.2M params, D012)
- [x] Training loop: bf16 autocast, EMA, warmup + cosine, resume, budget check, retention policy, `--smoke`
- [x] Batch size chosen from GPU measurements (16 spills past 8 GiB → batch 8, D012)
- [x] Log compute to `docs/COMPUTE.md`
- [x] Full training run: best val RMSE **12.46 mm/day at epoch 16**; early stop at epoch 36 (overfitting after 16), ~75 min, peak 4.81 GiB
- [x] Full metric suite on val: best RMSE/MAE of all models, BSS(64.5 mm) +0.055 vs clim ensemble, but dry bias −2.5 mm/day, q99 ratio 0.58, PSD −1.81: the blurry, extreme-shy behaviour the plan predicts (motivates Stage 2)

## Phase 4 — Residual diffusion (Week 4)

Exit: samples look like rain; validation CRPS below the U-Net's.

- [x] EDM preconditioning, loss, log-normal σ, Heun sampler (`vrishti/models/edm.py`); exact-denoiser sampler tests
- [x] σ_max = 20 instead of 80: 80 inflates 18-step sample spread by 5.1% (D013)
- [x] Residual target r = y − μ(x) with frozen U-Net (σ_data = 0.610 in transformed units)
- [x] Validation CRPS (8 members, every 5th val day) every 5k optimiser steps for model selection
- [x] Smoke test: 27.4M params, peak 5.81 GiB, finite samples; sampler batch 16 is fastest (0.38 s/member-day)
- [~] First overnight run (60k steps, ~11 h)

## Phase 5 — Tuning and test ensembles (Week 5)

Exit: final model frozen; `results/test_metrics.csv` written (test set touched once).

- [x] Tune σ range, LR, EMA; check spread–skill (sampler calibration D014–D016; default sampler frozen, D017)
- [x] Generate 16-member test ensembles, score in memory, keep 4 members + p10/p50/p90 (2026-12-09: 3 of 4 targets pass; see SUCCESS_TARGETS.md)

## Phase 6 — Ablations and figures (Week 6)

- [x] Six ablations from §7, validation only (D018–D020; ~100 MB per retrained variant, above the 70 MB guide)
- [x] PSD, FSS, case studies: Kerala Aug 2018, Assam–Meghalaya Jun 2022, Bihar Sep 2019 (D021)
- [x] 8 figures in `results/figures/` (`scripts/make_figures.py`)

## Phase 7 — Model card, demo, reproducibility (Week 7)

- [x] `docs/MODEL_CARD.md`
- [x] `app.py` Gradio demo, offline
- [x] Clean-clone reproduction of one table: 37 of 37 validation numbers (D022)

## Phase 8 — Finalise and release (Week 8; merges the old Phase 9)

**Part A — Research** (findings: [RELEASE_CHECKS.md](RELEASE_CHECKS.md))
- [x] IMD and ERA5 permissions
- [x] Privacy: what going public would expose
- [x] Is a fair PrecipCorrDiff comparison possible? (no)
- [x] ERA5 after January 2023 without sign-up (yes, ARCO-ERA5)

**Part B — Decisions (user)**
- [x] Fresh 2023–2025 test: fourth-root model passes 4 of 4 ([FRESH_TEST.md](FRESH_TEST.md), D025)
- [x] Final model: fourth-root, 12 steps; the previous model is kept as `unet_old` + `diffusion_old` (D026)
- [x] Licences: MIT for code, CC BY-NC 4.0 for models (D027). Publish on GitHub and Hugging Face, if IMD agrees
- [x] Credit: the author's name; commit history kept as it is

**Part C — Build (nothing public)**
- [x] Demo: final model by default, old model selectable, 2023–2025 days added
- [x] Report → `docs/report.pdf` (8 pages, compiled on Overleaf from `docs/overleaf/main.tex`). First version kept as `docs/report_old.pdf` (9 pages, `scripts/make_report.py`)
- [ ] User reviews the report
- [x] README headline figure, results table, demo GIF (`scripts/make_readme_figure.py`, `scripts/record_demo.py`)
- [x] Release package v1.0: final models, no IMD or ERA5 records, tested on a new date (15 July 2026), model page ([PUBLISH.md](PUBLISH.md), `scripts/build_release.py`)
- [x] Resume bullets (kept outside the repo)
- [x] Privacy check, tests, size check (1.6 GB), trial of the package from scratch, final model's 37 validation scores reproduced from a fresh clone

**Part D — Publish (only after the user's final yes)**
- [ ] Repo public; models as a GitHub release asset if permitted
- [ ] Hugging Face: user creates the account and uploads
- [ ] Check every public link and download
