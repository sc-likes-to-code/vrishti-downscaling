# Decision Log

Short, dated records of choices that a reader of the code would otherwise have to reverse-engineer.
Newest at the bottom. Format: context → decision → consequence.

---

### D001 — Python environment lives outside the project (2026-12-08)
- **Context:** PyTorch+CUDA alone is 3–5 GB; the project folder has a hard 3 GB cap. C: has ~16 GB free.
- **Decision:** venv at `E:\venvs\vrishti` (Python 3.13). Never inside `E:\MY PROJECTS\Vrishti`.
- **Consequence:** activate with `E:\venvs\vrishti\Scripts\Activate.ps1`. `check_budget.py` does not need to exclude it.

### D002 — Grid definitions live in one module (2026-12-08)
- **Context:** Three grids (1.5° coarse, 0.25° target, 0.25° static) must line up exactly; off-by-one padding bugs are silent.
- **Decision:** `vrishti/grids.py` is the single source of truth for lat/lon vectors and the IMD→136² padding. Every script imports from it; tests assert the invariants.
- **Consequence:** changing the box means editing one file and rerunning the tests.

### D003 — Target grid orientation: latitude ascending (2026-12-08)
- **Decision:** all stored arrays use ascending latitude (south→north, row 0 = 6.5°N) and ascending longitude. ERA5 (stored north→south in WeatherBench 2) is `sortby("latitude")` before cropping.
- **Consequence:** plots need `origin="lower"`.

### D004 — Data downloads are resumable per year (2026-12-08)
- **Context:** IMD server is flaky; ERA5 streaming takes hours.
- **Decision:** both download scripts write one year at a time and record finished years in a sidecar `data/<name>.years.json`; reruns skip finished years.
- **Consequence:** an interrupted run can just be restarted.

### D005 — Replace moisture divergence with total column water (2026-12-08)
- **Context:** `mean_vertically_integrated_moisture_divergence` in the WB2 1.5° 6-hourly store is NaN at every time step and cell (checked 1960–2022, all hours). The first substitute, `2m_dewpoint_temperature`, is also all-NaN, as is `mean_top_net_long_wave_radiation_flux`. A probe of candidates (1981 and 2010) found these populated: `total_column_water`, `total_column_vapor`, `surface_pressure`, `total_cloud_cover`, `boundary_layer_height`, `mean_surface_latent_heat_flux`, `10m_wind_speed`, `total_precipitation_24hr`.
- **Decision:** use `total_column_water` (vapour + cloud liquid/ice + rain/snow). TCW − TCWV is column condensate, a direct signal of precipitating systems. Still 8 surface/column variables, same network cost.
- **Consequence:** ablation 3 becomes "without moisture inputs (IVT, TCWV, TCW)". `get_era5.py` now fails fast if any variable is > 1% NaN in a year's crop.

### D006 — Store everything as (time, latitude, longitude) (2026-12-08)
- **Context:** WB2 zarrs are laid out `(time, longitude, latitude)`. Labelled xarray ops were fine, but raw `.values` came out transposed; this showed up as a *negative* spatial correlation between IMD and ERA5 JJAS means.
- **Decision:** `get_era5.py` and `get_static.py` transpose to `(…, latitude, longitude)` before saving.
- **Consequence:** downstream code can safely use `.values`. Any new WB2 read must transpose too.

### D007 — ERA5 halo starts 05-30 00 UTC, one zarr chunk per year (2026-12-08)
- **Context:** the d−1 alignment candidate for June 1 needs steps from May 30; appends to zarr fail if time chunks don't divide the per-year length.
- **Decision:** ERA5 window 05-30 00 UTC → 10-01 18 UTC (500 steps/year); IMD 122 days/year; both stored with one chunk per year.

### D008 — IMD day d ↔ ERA5 24 h ending 06 UTC on day d (2026-12-08, FROZEN)
- **Context:** IMD's rain day ends 08:30 IST (03 UTC) on date d; ERA5 has 6-hourly accumulations, so no window matches exactly. A one-day slip would silently ruin training.
- **Study:** `scripts/alignment_study.py` on train years 1981–2010 (3,660 days), IMD block-averaged to 1.5°, six candidate windows. Results in `results/alignment_study.csv` and `results/figures/alignment_study.png`.

  | ERA5 24 h window ends | r (all-India series) | mean per-cell r |
  |---|---|---|
  | 00 UTC d−1 | 0.789 | 0.315 |
  | 06 UTC d−1 | 0.827 | 0.363 |
  | 00 UTC d | 0.930 | 0.568 |
  | **06 UTC d** | **0.936** | **0.591** |
  | 00 UTC d+1 | 0.862 | 0.499 |
  | 06 UTC d+1 | 0.811 | 0.419 |

- **Decision:** IMD day d is paired with ERA5 steps at **12 UTC d−1, 18 UTC d−1, 00 UTC d, 06 UTC d** (each step's `total_precipitation_6hr` covers the preceding 6 h, so these sum to 06 UTC d−1 → 06 UTC d). These four steps of all 8 variables form the 32-channel input (plan §5.2). It is the best on both scores and only 3 h off IMD's 03 UTC cut-off; the 00 UTC d window is a close second, so the peak is clear and physically sensible.
- **Consequence:** the dataset code must take exactly these four timestamps per day. Do not revisit using val/test years.

### D009 — Project disk cap raised from 3 GB to 5 GB (2026-12-08)
- **Context:** user decision. Phase 1 data came to ~560 MB (vs 0.5 GB planned) and later phases need checkpoints, ensembles and figures.
- **Decision:** hard cap **5.0 GB**, alarm **4.8 GB** (`scripts/check_budget.py`). The retention rules in plan §4 still apply; the extra room is headroom, not permission to keep raw data.
- **Consequence:** the plan's "3 GB" figures (§0, §1, §4, §8, §11–12) are superseded; the README and CLAUDE.md quote 5 GB.

### D010 — GPU-first compute policy (2026-12-08)
- **Context:** user requirement: anything that runs well on the GPU must run on the RTX 4060 (8 GB), not the CPU.
- **Decision:** CUDA build of PyTorch in the venv. All training, sampling, metric computation and baselines with heavy array maths use torch tensors on `vrishti.device.get_device()`, which **raises** if CUDA is missing instead of silently falling back. `VRISHTI_ALLOW_CPU=1` is the only override, for tiny unit tests. I/O (zarr reads, downloads) stays on the CPU.
- **Consequence:** the eval harness and baselines in Phase 2 are written in torch, not numpy. Every run logs peak GPU memory.

### D011 — Baseline definitions (2026-12-08)
- **clim_mean (B0):** per-cell mean of train-year IMD for each calendar day, smoothed with an 11-day running window (end days use repeated edge values). Deterministic.
- **clim_ens (B0):** the same calendar day in each of the 30 train years, 30 members. The reference for CRPSS and BSS.
- **bilinear (B1):** ERA5 24 h precipitation in the D008 window, bilinear (`grid_sample`, `align_corners=True`) to the 0.25° grid, clipped at 0.
- **bcsd (B2):** per-land-cell empirical quantile mapping of B1 onto IMD, 1,001 quantiles pooled over JJAS train days; values outside the training range clamp to the extreme quantile (Mishra et al. 2020); tied model quantiles (e.g. zeros) map to the middle of their probability mass. It is the "interpolate then quantile-map" variant, not the original monthly BCSD with temporal disaggregation; named `bcsd` to match the plan.
- **Event probabilities** for deterministic models are 0/1, so their Brier scores are harsh by construction; CRPS of a deterministic forecast equals its MAE.

### D012 — Stage 1 U-Net: architecture and batch size (2026-12-08)
- **Model:** context encoder (3 residual blocks at 31×31, width 128, bilinear `grid_sample` onto the exact 136×136 target coordinates, conv to 64 channels) + U-Net 64-128-256-256, 2 res blocks per level, self-attention at 17×17, GroupNorm, dropout 0.1, bilinear-upsample + conv decoder. Inputs: 32 ERA5 channels (8 vars × the 4 D008 steps; precipitation log1p'd) and 6 static channels (orography, orography std, land–sea mask, IMD land mask, sin/cos day of year). **25.2M parameters**, slightly below the plan's ~30–35M; kept, as the measured memory leaves no room for wider layers at a useful batch size.
- **Target:** log1p(rain) standardised with train-land mean/std (`data/norm_stats.json`); masked MSE on land cells.
- **Batch size 8, not 16:** measured on the RTX 4060 Laptop GPU with bf16 autocast: batch 16 peaked at 7.89 GiB and spilled into shared system memory (0.59 it/s, ~9 samples/s); batch 8 peaks at 4.81 GiB at 3.87 it/s (~31 samples/s, ~2 min/epoch); batch 4 gave no further speed-up. No gradient accumulation needed: the effective batch of 8 is fine for regression.
- **Schedule:** AdamW lr 2e-4, 500-step warmup, cosine to 0 over 100 epochs; EMA 0.999 (with warm-up); grad clip 1.0; model selection on validation RMSE (mm/day) of the EMA weights every 2 epochs; patience 20 epochs.
- **Whole dataset resident on the GPU** (~1.1 GiB for train + val), so there is no data loader and no CPU work in the training loop (D010).

### D013 — Diffusion sampler: sigma_max = 20, not 80 (2026-12-08)
- **Context:** the EDM default σ_max = 80 comes from images with σ_data = 0.5. With the exact denoiser for Gaussian data (σ_data = 0.7, the expected residual scale), the deterministic Heun sampler's discretisation error **inflates the sample standard deviation**, which feeds straight into ensemble spread and the calibration target:

  | σ_max | 8 steps | 18 steps | 32 steps |
  |---|---|---|---|
  | 80 | +34.0% | +5.1% | +1.6% |
  | 40 | +25.8% | +3.9% | +1.2% |
  | 20 | +19.5% | +3.0% | +0.9% |
  | 10 | +14.0% | +2.1% | +0.5% |

  (128 steps converge to < 0.5% for all; checked in `tests/test_edm.py`.)
- **Decision:** σ_max = 20 (still ~30× the residual scale, so the prior covers the data), σ_min = 0.002, ρ = 7, 18 Heun steps. The residual ~3% inflation at 18 steps is known and small next to the 0.8–1.2 spread–skill target; the steps ablation (plan §7.4) will measure it on real samples.

### D014 — Diffusion training stopped early at the step-5,000 model; churn/noise calibration grid (2026-12-08)
- **Training outcome:** with patience 4 evaluations at every 5,000 steps, the run stopped at step 25,000. Validation CRPS (8 members, every 5th val day) was 3.778 → 3.782 → 3.789 → 3.795 → 3.796 while the training loss fell 0.468 → 0.38 and spread–skill fell 0.76 → 0.73: the residual model fits the training years more tightly without generalising better. The step-5,000 EMA weights are kept (`best_ema_fp16.pt`). Not retrained with stronger regularisation: the gap is small and the plan's budget favours calibrating the sampler.
- **Calibration grid:** EDM's per-step churn is γ = min(s_churn / steps, √2 − 1), so with 18 steps any s_churn ≥ 7.5 hits the cap and is identical; the original grid's s_churn 15 and 30 were the same setting. The grid now tests no churn (18 and 32 steps), sub-cap churn (s_churn 5, γ 0.28), capped churn, and capped churn with s_noise 1.03 / 1.07 / 1.12. s_noise > 1 adds more noise than the churn step assumes, which is the knob that widens an under-dispersed ensemble. All on validation only; selection = lowest CRPS with spread–skill in [0.8, 1.2].

### D015 — Sampler calibration: second pass beyond the grid edge (2026-12-08)
- **First pass (validation, every 5th day, 16 members):**

  | Setting | CRPS | Spread–skill | Rank flatness |
  |---|---|---|---|
  | 18 steps, deterministic | **3.779** | 0.756 | 0.131 |
  | 32 steps, deterministic | 3.784 | 0.737 | 0.141 |
  | churn 5 | 3.827 | 0.707 | 0.168 |
  | churn 40 (γ cap) | 3.845 | 0.698 | 0.181 |
  | churn 40, s_noise 1.03 | 3.831 | 0.735 | 0.162 |
  | churn 40, s_noise 1.07 | 3.814 | 0.787 | 0.137 |
  | churn 40, s_noise 1.12 | 3.796 | **0.857** | **0.106** |

- **Findings:** churn alone *narrows* the ensemble (re-noise-then-denoise pulls samples towards the conditional mean). More steps also narrow it, as D013 predicted (less discretisation inflation). Only s_noise > 1 widens it, and it improves CRPS, spread–skill and flatness together.
- **Decision:** the rule picked the last grid point (s_noise 1.12), with every metric still improving, so the optimum is beyond the grid edge. A second validation-only pass tests s_noise 1.17, 1.22 and 1.30 with the same rule (lowest CRPS with spread–skill in [0.8, 1.2]) over both passes. This is ordinary tuning on validation; the test set is still untouched.
- **Second pass:**

  | Setting | CRPS | Spread–skill | Rank flatness |
  |---|---|---|---|
  | churn 40, s_noise 1.17 | 3.783 | 0.934 | 0.078 |
  | churn 40, s_noise 1.22 | 3.774 | 1.017 | 0.050 |
  | churn 40, s_noise 1.30 | **3.767** | 1.165 | **0.021** |

- **Frozen sampler (by the pre-set rule, over both passes):** 18 Heun steps, σ_max 20, s_churn 40 (γ = √2 − 1) on σ ∈ [0.05, 10], **s_noise 1.30**. It is the only setting that beats the deterministic default's CRPS (3.767 vs 3.779) and has a nearly flat rank histogram. Caveat: spread–skill 1.165 sits close to the 1.2 upper bound, and s_noise 1.22 (1.017) is within 0.2% CRPS; the rule was set before the sweep, so it is followed rather than re-picked by eye. Not extended further: going past 1.30 would leave the spread–skill target.

### D016 — Sampler re-calibrated with the fine-scale (PSD) target (2026-12-08)
- **Finding (full validation, 610 days, 16 members):** the D015 sampler (s_noise 1.30, s_tmin 0.05) met calibration (spread–skill 1.153, rank flatness 0.024) and CRPS 3.825 (deterministic default 3.828), but the PSD log-ratio below 200 km rose from **+0.09 to +0.59**, i.e. ~4× too much fine-scale power. That fails success target 4 (|value| ≤ 0.15). The extra noise injected at small σ is not fully removed by the last Heun steps and shows up as speckle.
- **Fix:** the D015 rule only scored CRPS and spread, so it could not see this. A third validation-only pass adds the PSD log-ratio to the sweep and the rule becomes: lowest CRPS among settings with spread–skill in [0.8, 1.2] **and** |PSD log-ratio| ≤ 0.15, i.e. every validation target a sampler setting can affect. The knob is s_tmin: raising it stops the extra noise before the low-σ steps that draw fine detail, so spread is added at larger scales only. Grid: deterministic 18 steps; s_noise 1.17 / 1.22 / 1.30 at s_tmin 0.05; s_noise 1.30 and 1.45 at s_tmin 0.5 and 2.0.
- The test split has not been touched: the chained test run never started, because the validation run before it exited with an error (a table-printing bug, fixed).
- **Result (validation, every 5th day, 16 members):**

  | Setting | CRPS | Spread–skill | Flatness | PSD log-ratio |
  |---|---|---|---|---|
  | 18 steps, deterministic | 3.779 | 0.756 | 0.131 | **+0.042** |
  | s_noise 1.17, s_tmin 0.05 | 3.783 | 0.934 | 0.078 | +0.329 |
  | s_noise 1.22, s_tmin 0.05 | 3.774 | 1.017 | 0.050 | +0.417 |
  | s_noise 1.30, s_tmin 0.05 | 3.767 | 1.165 | 0.021 | +0.555 |
  | s_noise 1.30, s_tmin 0.5 | 3.771 | 1.222 | 0.026 | +0.622 |
  | s_noise 1.30, s_tmin 2.0 | **3.749** | 1.209 | 0.027 | +0.583 |
  | s_noise 1.45, s_tmin 0.5 | 3.797 | 1.571 | 0.070 | +0.890 |
  | s_noise 1.45, s_tmin 2.0 | 3.776 | 1.516 | 0.077 | +0.831 |

- **No setting meets both spread–skill and PSD.** Fine-scale power rises with s_noise whatever s_tmin is: with s_noise > 1 the state is noisier than the σ the denoiser is told, so each step under-denoises and the excess survives as speckle. Spread bought this way is noise, not information. The sampler cannot fix the ensemble's under-dispersion; that is a property of the trained model (D014: spread shrank as training went on). CRPS differs by at most 0.8% across all settings.
- (The script's first version of this pass printed the old rule's pick because the PSD condition was not applied; the rule is now in `select()` and was re-applied to the saved sweep, `results/calibration_sweep_psd.csv`.)

### D017 — Frozen for test: default sampler is primary (2026-12-09)
- **Primary result:** the residual diffusion model at step 5,000 (`best_ema_fp16.pt`) with the default deterministic Heun sampler (18 steps, σ_max 20, no churn), 16 members. Chosen with the user before any test number existed. Reason: it keeps realistic fine-scale structure (validation PSD +0.04 to +0.09) and its CRPS is within 0.8% of every sampler setting; the extra spread from s_noise > 1 is speckle, not uncertainty (D016). Expected consequence: target 2 (calibration) likely fails on test with spread–skill ≈ 0.75, and is reported as such.
- **Secondary, pre-declared:** the same model with s_churn 40, s_tmin 0.05, s_tmax 10, s_noise 1.22 (validation spread–skill 1.02, PSD +0.42), scored on test as `diffusion_noise122` to show the trade-off. It cannot replace the primary after the test results are seen.
- D015's s_noise 1.30 is superseded.

### D018 — How the Phase 6 ablations are run (2026-12-09)
- **Validation only.** Every ablation is scored on 2011–2015; the test split stays closed after the Phase 5 run.
- **Same architecture, information removed.** Input ablations set the dropped inputs to 0 (their standardised mean) during both training and inference, so parameter counts and the training recipe are identical and only the information changes. Implemented in `GPUSplit(ablation=...)`; configs in `configs/ablations/` inherit the main configs via `base:`.
  - *No static fields (§7.2):* orography, orography std and land–sea mask zeroed. The IMD land mask (the output domain) and day-of-year are kept.
  - *No moisture inputs (§7.3):* IVT and total column water zeroed. TCW stands in for the moisture divergence that is all-NaN in the WB2 store (D005); total column water vapour is kept as the thermodynamic moisture input.
  - *Target transform (§7.6):* rain^0.25 standardised with train-land statistics instead of log1p.
  - *Direct diffusion (§7.1):* μ = 0, so the diffusion model generates the whole (transformed) field; σ_data is recomputed from the target.
- **Both stages retrained** for 7.2, 7.3 and 7.6 (the inputs and transform feed the U-Net too), with the unchanged U-Net recipe (D012). Diffusion ablations keep the main LR schedule (60k-step cosine) and the 5k-step evaluation grid, capped at 20k steps with patience 2: the main run peaked at 5k, so this covers its best region at about half the cost.
- **Scoring:** the full validation evaluation (`python -m vrishti.eval --model diffusion_<id>`), default sampler, 16 members, comparable with the main model's 3.828 CRPS.
- **Disk:** each ablation keeps a U-Net and a diffusion fp16 checkpoint (~100 MB, above the plan's 70 MB guide); `last.pt` files are deleted when each run finishes.
- **Not possible:** a fresh 2023–24 test set. The WeatherBench2 ERA5 store used here ends on 2023-01-10.

### D019 — Sampling ablations: 12 steps meets spread and PSD together on validation (2026-12-09)
- **Steps (validation every 5th day, 16 members, default deterministic sampler):** 8 / 12 / 18 / 32 steps give CRPS 3.744 / 3.767 / 3.779 / 3.784, spread–skill 0.95 / 0.80 / 0.76 / 0.74, PSD +0.28 / +0.11 / +0.04 / +0.02, at 0.17 / 0.26 / 0.39 / 0.70 s per member-day. Fewer Heun steps leave more of the sampling noise unresolved, which widens the ensemble and adds fine-scale power; more steps converge towards a sharper but narrower ensemble.
- **12 steps passes targets 2 and 4 together on validation** (spread–skill 0.80, PSD +0.11), which no churn/noise setting did (D016), and is 1.5× faster than 18. The calibration grid varied churn and noise at fixed 18 steps and never tried fewer steps.
- **Not swapped into the test result.** The test set was already scored with the frozen 18-step sampler (D017); choosing a new sampler now would be selection after seeing test data. The 18-step primary stays the headline. 12 steps is recorded as the recommended setting for future use and the demo, flagged as validation-selected after the test scoring. Its spread–skill is right at the 0.8 edge, so it is a marginal pass, not a robust one.
- **Ensemble size:** fair CRPS is flat from 2 to 32 members (3.780–3.781; between-group sd 0.019 at 2 members, 0.005 at 16), as expected for an unbiased estimator. 16 members is ample for the scores; more members only help maps of probabilities and quantiles.

### D020 — Ablation results; the headline model stays (2026-12-10)
- **Full validation set (2011–2015, 610 days, 16 members, default sampler).** Source: `results/ablation_table.csv`, `results/figures/fig8_ablations.png`.

  | Variant | CRPS (change) | Bias | Spread–skill | BSS 64.5 mm | CSI 64.5 mm | PSD log-ratio | q99 ratio |
  |---|---|---|---|---|---|---|---|
  | Main model | 3.828 | −1.37 | 0.750 | 0.178 | 0.140 | +0.086 | 0.83 |
  | No U-Net first guess (direct) | 4.024 (+5.1%) | −1.81 | 0.771 | 0.112 | 0.040 | +0.078 | 0.74 |
  | No static fields | 3.818 (−0.2%) | −1.36 | 0.774 | 0.180 | 0.141 | +0.114 | 0.84 |
  | No IVT / column water | 3.847 (+0.5%) | −0.86 | 0.790 | 0.173 | 0.163 | +0.133 | 0.89 |
  | Fourth-root transform | **3.781 (−1.2%)** | −0.78 | **0.811** | **0.181** | 0.162 | +0.100 | 0.90 |

- **The U-Net first guess helps.** It is the only large effect. The direct model was still improving at its 20k-step cap, so +5.1% compares equal budgets and may overstate the gap at convergence.
- **Static fields and IVT / column water made no clear difference.** This does not show that terrain or moisture are irrelevant: the networks keep the IMD land mask, learn fixed geography from a fixed grid, and still receive 6 h precipitation, total column water vapour, pressure, winds and temperature.
- **The fourth-root transform is the best variant** and meets all four targets on validation (U-Net with the same transform: CRPS 5.030, BSS 0.057, PSD −1.75). Spread–skill 0.811 only just clears 0.8.
- **Limits:** one training run per variant and no seed-to-seed spread measured, so differences around 1% are not established. Checkpoints were selected on days from this same validation set.
- **Decision:** the log1p model and its test scores (D017) stay the headline. The fourth-root model is not scored on test: that would be choosing a model after seeing test results. It is recorded as the best candidate for any future version, which would need fresh test data (none in the current ERA5 store, D018).
- Scoring of the last variant was interrupted by a PC restart and rerun in full; no other run was affected.

### D021 — What the figures and case studies show (2026-12-10)
- **Target 4 passes on an average that hides opposite errors.** On test, the diffusion fields are slightly too smooth at about 150–500 km and too noisy below 100 km, with roughly twice IMD's power at the finest scale (fig3). State this next to the +0.124.
- **The ensemble is too narrow and too dry:** observations fall above every member 9.7% of the time, against 5.9% if calibrated (fig5).
- **FSS:** at 10 mm, single diffusion members score worst at 28 km and best from 139 km up; BCSD is best at 64.5 mm (fig4).
- **Case studies** (fig2, `results/case_studies.csv`; peak day, area mean in mm):

  | Event | IMD | Diffusion (4 members) | U-Net | BCSD | ERA5 bilinear | Cells inside p10–p90 |
  |---|---|---|---|---|---|---|
  | Kerala, 2018-08-16 | 71 | 39–54 | 42 | 111 | 53 | 53% |
  | Assam–Meghalaya, 2022-06-17 | 82 | 43–59 | 47 | 76 | 55 | 58% |
  | Bihar, 2019-09-29 | 69 | 43–52 | 40 | 99 | 57 | 59% |

  All saved members fall short of the observed area mean in all three events, and p10–p90 covers 53–59% of cells against a nominal 80%. The events were picked for being observed extremes, so some shortfall is expected; the test-wide dry bias (−1.66 mm/day) shows it is not only selection.

### D022 — Clean-clone reproduction and demo settings (2026-12-10)
- **Method:** fresh GitHub clone (1e1dd64), new environment from the pinned requirements, then the tests and `scripts/reproduce.py`.
- **Result:** 37 tests pass and **37 of 37 validation numbers match with zero difference** (`results/reproduction_val.csv`). Test years were not re-scored.
- **Final model (2026-12-11):** the same check from a fresh clone (e477707), using the existing environment, also matched **37 of 37** with zero difference (`results/reproduction_val_final.csv`).
- **Rebuilt from source:** the static fields and the 2022 IMD and ERA5 data, all identical to the stored copies. **Copied:** all other years and the two checkpoints. Retraining was not repeated.
- **Limit:** same PC, GPU and driver, so this shows the repository is complete, not that other hardware gives identical numbers. Hence the 0.5% tolerance.
- **Bug found and fixed:** `get_era5.py` saved everything, then never exited. zarr's exit cleanup hangs on Windows when closing the event loop that gcsfs used (confirmed by stack dump). The script now flushes its output and calls `os._exit(0)`; a 2022 rerun exits cleanly with identical data.
- **Demo:** `app.py` uses 12 sampling steps (D019) and 16 members by default, runs fully offline on 127.0.0.1, and has no Share button because that would upload to Hugging Face.

### D023 — Release research (2026-12-10)
- Phases 8 and 9 are merged. Findings are in `docs/RELEASE_CHECKS.md`.
- **Ask IMD first:** the download site's disclaimer requires permission to reproduce its data, so no public model release until that is resolved.
- **PrecipCorrDiff is not scored against:** it takes IMD observations as input.
- **Corrects D018:** a fresh 2023–2025 test is possible, using ARCO-ERA5 (seven inputs exact, moisture transport approximate). Not run; it needs the user's go-ahead and fixed rules beforehand.

### D024 — Fresh 2023–2025 test (2026-12-10)
- The rules are in `docs/FRESH_TEST.md`, committed before any forecast for these years existed.
- The new data sits in separate stores (`data/imd_fresh.zarr`, `data/era5_fresh.zarr`), so the original data is untouched. `vrishti.eval --split fresh` needs `--final`, like the test split.
- Evaluation now also saves daily CRPS, for the paired bootstrap.

### D025 — Fresh-test outcome: fourth-root model, 12 steps (2026-12-10)
- On 2023–2025 the fourth-root model passes all four targets; the main model fails calibration again. CRPS 3.823 against 3.890, difference −0.067 (95% interval −0.080 to −0.058).
- 12 steps also passes all four for the fourth-root model, with CRPS 0.3% lower, so the pre-registered rule recommends it.
- This is the rules' recommendation; the user decides. The 2016–2022 headline results stay as they are. Full scores and caveats: `docs/FRESH_TEST.md`.

### D026 — Final model: fourth-root; previous model renamed "old" (2026-12-10)
- The user approved D025's recommendation and asked to keep the previous model, marked as old.
- Checkpoint folders: `unet` is now `unet_old`, `diffusion` is now `diffusion_old`. The final model keeps its names (`unet_pow025`, `diffusion_pow025`), which match its result files.
- Saved configs and result files still say `unet` and `diffusion` for the old model. Loading falls back to the renamed folders, so old commands and records still work (`checkpoint_path` in `vrishti/eval/forecasts.py`).
- The 2016–2022 numbers belong to the old model. The final model was not scored on those years and will not be.

### D027 — Licences and release (2026-12-11)
- The user chose MIT for the code and CC BY-NC 4.0 for the models. Non-commercial, because IMD restricts commercial use of its data.
- The commit history is kept as it is.
- The public report is the Overleaf version (`docs/report.pdf`). Nothing is published until IMD replies and the user gives a final yes: `docs/PUBLISH.md`.

## README shows no maps of IMD values (2026-12-31)
IMD has not yet answered the permission request of 2026-12-10, so the README uses a diagram and score tables instead of the demo recording and map figure. The public copy leaves out all figures, the report PDFs and notebook outputs, and starts a new history.
