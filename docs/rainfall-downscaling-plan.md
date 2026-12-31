# Vrishti: Calibrated Diffusion Ensembles That Turn Coarse Global Weather Data into District-Scale Monsoon Rainfall over India

*Vrishti (वृष्टि) is Sanskrit and Hindi for "rainfall". Tagline: **coarse sky in, honest odds out.** Repo name: `vrishti-ens`.*

**An 8-week build plan for one person, an RTX 4060 (8 GB), 16 GB of RAM and a project folder no larger than 3 GB**

> **Update 2026-12-08:** the project cap is now **5 GB** (alarm 4.8 GB), and all heavy compute is GPU-first. See `docs/DECISIONS.md` D009 and D010. Figures of 3 GB below are historical.

---

## 0. One-paragraph pitch

Global reanalyses and climate models give rainfall at about 100–150 km resolution. Floods, landslides and crop losses in India happen at district scale (about 25 km) and are driven by extremes that coarse models smooth away. Vrishti takes coarse ERA5 atmospheric fields at 1.5° and generates an **ensemble of plausible 0.25° daily rainfall maps** that match IMD's gauge-based observations. Each day gets calibrated probabilities, such as P(rain ≥ 64.5 mm, IMD's "heavy rain" threshold), not one blurry average. The method follows the two-stage *regression + residual diffusion* design of NVIDIA's CorrDiff, rebuilt small enough to train on a single 8 GB consumer GPU, and applied to the Indian summer monsoon.

**The research question:** can a diffusion model trained on about 3,700 monsoon days produce rainfall ensembles that beat deterministic deep learning and classical statistical downscaling on (a) calibration, (b) heavy-rain detection and (c) realistic spatial structure?

**Closest prior work, and how Vrishti differs.** *PrecipCorrDiff* (Kumar et al., IITM Pune / IMD / NVIDIA, arXiv:2610.19994, October 2026) applies CorrDiff to IMD rainfall. Its input is IMD's own 0.25° observed rainfall (plus ERA5 dew point and orography), and its output is 0.0625°, a 4× super-resolution of observations. It reports CRPS, power spectra and FSS from 8 samples. No code or weights were found, only test outputs on Zenodo. Vrishti is positioned against it on four points:

| | PrecipCorrDiff | Vrishti |
|---|---|---|
| Input | Observed IMD rainfall, 0.25° | **Model/reanalysis atmosphere** (ERA5, 1.5°), with no rainfall observations at inference |
| Task | Super-resolution of observations (4×) | **Bias correction and downscaling together** (6×, ERA5 → IMD), the setting needed to downscale forecasts and climate projections |
| Evaluation | CRPS, power spectra, FSS | Those, **plus** spread–skill, rank histograms, and Brier/reliability at IMD's heavy-rain thresholds: are the probabilities trustworthy? |
| Openness and compute | No code found; large-GPU training | **Open code and weights**, reproducible on one 8 GB consumer GPU, project under 3 GB |

Cite PrecipCorrDiff in the README and report. If its Zenodo outputs overlap the test years (2016–2018), compare against them in the 0.25° evaluation as an extra reference.

---

## 1. Hard constraints and how the plan meets them

| Constraint | How it's met |
|---|---|
| No sign-ups anywhere | IMD rainfall: anonymous form download (via `imdlib`). ERA5: public Google Cloud bucket, `token="anon"`. No Kaggle, Earthdata, CDS or W&B. Logging uses local TensorBoard or CSV. |
| Project folder ≤ 3 GB | Raw data is **streamed and subset on the fly, never stored**. Processed data is about 0.4 GB, and checkpoints are capped by a retention policy. `scripts/check_budget.py` fails the run if the folder passes 2.8 GB. See §4. |
| 8 GB of GPU memory | A U-Net of about 35M parameters at 136×136, bf16 autocast, batch 8–16, and gradient checkpointing if needed. Every stage logs `torch.cuda.max_memory_allocated()`. |
| 16 GB of RAM | The whole processed dataset (about 0.4 GB) fits in RAM, so there's no data-loader complexity. ERA5 is streamed one year and one variable at a time (about 60 MB each). |
| Windows | No Flash-Attention, `bitsandbytes` or `torch.compile` needed, so native Windows works. WSL2 is optional. |

> **Environment caveat:** PyTorch with CUDA takes about 3–5 GB by itself. Keep the Python environment (venv/conda) **outside** the project folder. The 3 GB budget covers code, data, checkpoints, outputs and logs, not the installed libraries.

---

## 2. Data sources (checked 2026-12-08)

### 2.1 Target: IMD daily gridded rainfall, 0.25°
- **What:** the gauge-based daily rainfall analysis over India from IMD Pune, 1901 to present.
- **Grid** (from `imdlib`'s grid definition): lon 66.5→100.0, lat 6.5→38.5, step 0.25 → **135 × 129** cells. Ocean and outside-India cells are missing-value cells, which become the land mask.
- **Access:** an anonymous POST form at `https://imdpune.gov.in/cmpg/Griddata/rainfall.php`, wrapped by `pip install imdlib`. One binary `.grd` file per year, about 25 MB.
- **Known risk:** the IMD server is sometimes down. Use retries with backoff and download one year at a time (§3.1).

### 2.2 Inputs: ERA5 at 1.5°, 6-hourly (WeatherBench 2 copy)
- **Store:** `gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr`
- **Coverage:** 1959-01-01 to 2023-01-10, 6-hourly, a 240 × 121 global grid, 13 pressure levels.
- **Chunking (measured):** 8 time steps × full globe per chunk. A surface variable chunk is about **0.8 MB compressed**; a pressure-level chunk is about **10 MB** because it holds all 13 levels.
- **Consequence:** you can't download "just India". Every chunk you touch is global, so the cost is in network transfer, not disk. That's why the core input set is **surface and column variables only**.

| Variable (store name) | Why it matters for monsoon rain |
|---|---|
| `total_precipitation_6hr` | ERA5's own rainfall, the strongest single predictor |
| `total_column_water_vapour` | How much moisture is available |
| `integrated_vapor_transport` | Moisture flux (atmospheric rivers, the monsoon jet) |
| `mean_vertically_integrated_moisture_divergence` | Moisture convergence, which tends to come before rain |
| `mean_sea_level_pressure` | Monsoon trough and depressions |
| `10m_u_component_of_wind`, `10m_v_component_of_wind` | Onshore flow against the Western Ghats and Himalaya |
| `2m_temperature` | Land–sea contrast and heat lows |

**Network cost:** each June–September (JJAS) year touches about 62 chunks per variable. For 1981–2022 that's about 2,600 chunks × 0.8 MB ≈ **2.1 GB streamed per variable**, so **about 17 GB in total for 8 variables**, run once overnight. Nothing raw is written to disk.

*Optional (stretch only):* `u_component_of_wind`, `v_component_of_wind` and `specific_humidity` at 850 hPa cost **about 25 GB of transfer each** for 1981–2022. Add one only as an ablation, ideally on 2001–2022.

### 2.3 Static high-resolution fields: ERA5 0.25° invariants
- **Store:** `gs://weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr`
- **Fields:** `geopotential_at_surface` (orography), `standard_deviation_of_orography`, `land_sea_mask`. Each is one 721 × 1440 array of about 2.7 MB.
- The 0.25° ERA5 grid lines up exactly with IMD's grid (both on multiples of 0.25°), so the crop needs no regridding.

### 2.4 Grids used in the model

| Role | Box | Resolution | Shape |
|---|---|---|---|
| Coarse input (with ocean context) | lat 0→45, lon 58.5→103.5 | 1.5° | 31 × 31 × C |
| Target / output | lat 6.5→40.25, lon 66.5→100.25 (IMD grid padded 7 rows north and 1 column east) | 0.25° | 136 × 136 |
| Static | same as the target | 0.25° | 136 × 136 × 3 |

136 is divisible by 8, so a 3-level U-Net works without awkward cropping. Padded cells are masked out of every loss and metric.

### 2.5 Time period and splits (blocked by year, no leakage)

| Split | Years (JJAS only) | Days |
|---|---|---|
| Train | 1981–2010 | 3,660 |
| Validation (model selection, early stopping) | 2011–2015 | 610 |
| Test (touched once, at the end) | 2016–2022 | 854 |

The ERA5 store ends on 2023-01-10, so 2022 is the last usable monsoon. The test set includes the **Kerala floods of August 2018** and several Assam and Bihar flood seasons for case studies. Normalisation statistics come from the train years only.

---

## 3. Data pipeline (Week 1)

### 3.1 IMD, one year at a time so raw files never pile up
```python
# scripts/get_imd.py  (pip install imdlib numpy zarr)
import imdlib as imd, numpy as np, os, shutil, time

RAW = "data/_tmp_imd"          # deleted after each year
for year in range(1981, 2023):
    for attempt in range(5):
        try:
            imd.get_data("rain", year, year, fn_format="yearwise", file_dir=RAW)
            break
        except Exception as e:
            print(year, "retry", attempt, e); time.sleep(30 * (attempt + 1))
    da = imd.open_data("rain", year, year, "yearwise", RAW).get_xarray()   # check the signature against your imdlib version
    da = da.where(da != -999.0)                                           # missing -> NaN
    jjas = da.sel(time=da.time.dt.month.isin([6, 7, 8, 9]))
    # pad to the 136x136 target box, cast to float16, append to data/imd_jjas.zarr ...
    shutil.rmtree(RAW)                                                    # peak temporary disk use: about 25 MB
```
*Before writing the loop, check `get_data`/`open_data`/`load` against the docs for your installed `imdlib` version. The API has changed between versions.*

### 3.2 ERA5, streamed, cropped and saved small
```python
# scripts/get_era5.py  (pip install xarray zarr gcsfs dask)
import xarray as xr, numpy as np

URL = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
VARS = ["total_precipitation_6hr", "total_column_water_vapour", "integrated_vapor_transport",
        "mean_vertically_integrated_moisture_divergence", "mean_sea_level_pressure",
        "10m_u_component_of_wind", "10m_v_component_of_wind", "2m_temperature"]

ds = xr.open_zarr(URL, storage_options={"token": "anon"}, chunks=None)
ds = ds.sortby("latitude")                                  # check the latitude order once
box = dict(latitude=slice(0, 45), longitude=slice(58.5, 103.5))

for year in range(1981, 2023):
    t = slice(f"{year}-05-31", f"{year}-10-01")             # 1-day halo for the time-alignment study
    sub = ds[VARS].sel(time=t, **box).load()                # streams about 62 global chunks per variable
    sub["total_precipitation_6hr"] *= 1000.0                # metres -> mm
    sub.astype("float32").to_zarr("data/era5_jjas.zarr", append_dim="time" if year > 1981 else None,
                                  mode="a" if year > 1981 else "w")
```
- Store 6-hourly, not daily means. The extra size is about 300 MB versus 70 MB, and it enables the alignment study in §3.4.
- Don't use `fsspec` local caching (`simplecache::`), or the raw chunks will land on disk.

### 3.3 Static fields
Read the three 0.25° invariants once, crop to the 136 × 136 target box and save `data/static.npz` (under 1 MB).

### 3.4 Data-quality checks (these write the data card)
1. **Time-alignment study.** IMD's rain day ends at 08:30 IST (03 UTC), but ERA5 has 6-hourly steps, so the windows can't match exactly. Correlate IMD day *d* against ERA5 24 h sums ending at 00 UTC and 06 UTC on days *d−1*, *d* and *d+1*. Pick the best, document it and freeze it. A one-day mismatch here would quietly ruin the whole project.
2. Land mask: count the valid IMD cells. Check the mask is identical across all years.
3. Missing values: IMD missing-day fraction per year, and ERA5 NaN check.
4. Distribution: share of dry days (< 0.1 mm), 99th and 99.9th percentiles, and the maximum. Expect heavy tails.
5. Sanity maps: JJAS mean rainfall from IMD next to ERA5. You should see the Western Ghats, Northeast and Himalayan foothill maxima, and the ERA5 bias.

**Week 1 is done when** `data/` holds `imd_jjas.zarr`, `era5_jjas.zarr` and `static.npz` (≤ 0.5 GB in total), `notebooks/01_eda.ipynb` renders, and `docs/DATA_CARD.md` records the sources, grids, alignment choice and known issues.

---

## 4. Storage budget (cap: 3.0 GB, alarm at 2.8 GB)

| Item | Size |
|---|---|
| IMD JJAS 1981–2022, float16, 136², zstd-compressed | ~0.10–0.18 GB |
| ERA5 JJAS 6-hourly, 8 variables, 31², float32 compressed | ~0.25–0.30 GB |
| Static fields | < 0.01 GB |
| **Data subtotal** | **≤ 0.5 GB** |
| Checkpoints: 1 resumable per active run (weights, EMA, optimizer ≈ 4× weights ≈ 0.55 GB for 35M parameters) plus a best-EMA file per finished model in fp16 (~0.07 GB each) | ≤ 1.0 GB |
| Test-set outputs: 4 kept ensemble members plus p10/p50/p90 per day, land cells only, float16 | ~0.15 GB |
| Metrics, CSV/TensorBoard logs, figures, GIFs | ~0.15 GB |
| Demo assets and report PDF | ~0.10 GB |
| **Total planned** | **~1.9 GB** (about 1.1 GB headroom) |

**Retention rules (enforce them in code, not by memory):**
- Each run keeps `last.pt` (resumable) and `best_ema_fp16.pt`. When a run finishes, delete `last.pt`.
- Ablation runs keep **only metrics and `best_ema_fp16.pt`** (about 70 MB each, at most 6 ablations).
- Full 16-member test ensembles are generated, scored **in memory** and thrown away. Only summaries and a few members are saved.
- `scripts/check_budget.py` runs at the start of every training script and exits if the folder is over 2.8 GB.

---

## 5. Models

### 5.1 Target transform
Rain is zero-heavy with a long tail. Train on `y = log1p(rain_mm)` and standardise with train-set mean and standard deviation over land cells. Invert the transform for every metric. *(Ablation: `rain^0.25`.)*

### 5.2 Conditioning input (shared by all deep models)
- The ERA5 31 × 31 × 32 tensor (8 variables × 4 six-hourly steps) goes through a **coarse context encoder** (3 conv blocks), then a learned upsample (bilinear plus conv) to 136 × 136, then a crop to the target box. This keeps the ocean upstream in context (Arabian Sea and Bay of Bengal) instead of cutting it off at the coastline.
- That output is concatenated with **static** orography, orography standard deviation, land–sea mask, plus sin/cos of day-of-year.

### 5.3 Baselines (Week 2, before any deep learning)
| ID | Baseline | Why include it |
|---|---|---|
| B0 | Climatology (day-of-year mean per cell) plus a climatological ensemble (rain on the same calendar day in all train years) | The floor for probabilistic skill |
| B1 | Bilinear interpolation of ERA5 precipitation to 0.25° | The "do nothing clever" baseline |
| B2 | **BCSD / quantile mapping**: per-cell empirical quantile mapping of interpolated ERA5 rainfall to IMD | Classical statistical downscaling, the one hydrologists actually use |

### 5.4 Stage 1: deterministic U-Net (Week 3)
- About 30–35M parameters: channels 64-128-256-256, 2 residual blocks per level, attention only at 17 × 17.
- Loss: masked MSE on transformed rain. (Ablation: MSE plus a weighted term for cells ≥ 64.5 mm.)
- Expected result: the best RMSE of all models but blurry fields that **under-predict extremes**. That failure is what motivates Stage 2.

### 5.5 Stage 2: residual diffusion (Weeks 4–5, the main contribution)
- Following CorrDiff: **residual r = y − μ(x)**, where μ is the frozen Stage 1 U-Net. A diffusion model learns p(r | x, μ, statics). Modelling the residual is easier than modelling the full field and much more data-efficient, which matters with only 3,660 training days.
- **Formulation:** EDM (Karras et al., 2022) with σ-preconditioning, a log-normal σ sampling distribution in training and a deterministic Heun sampler with 18–32 steps.
- **Denoiser:** the same U-Net backbone (about 35M parameters) plus a σ embedding. Input channels are the noisy residual, μ, the encoded ERA5 context and the statics.
- **Training:** AdamW at 2e-4 with cosine decay, EMA 0.999, bf16 autocast, batch 8–16 with gradient accumulation to an effective 32, and about 100–200k iterations. Select the model on **validation CRPS** from 8-member ensembles every 5k iterations, not on loss.
- **Inference:** 16 members per day. Output = μ + sampled residual, inverse-transformed and clipped at ≥ 0.

### 5.6 Memory and time estimates (measure, then correct this table)

| Stage | Est. peak GPU memory | Est. wall-clock on a 4060 |
|---|---|---|
| U-Net, 35M parameters, batch 16, bf16 | 4–5 GB | 2–3 h for about 200 epochs |
| Diffusion training, batch 8–16, bf16 | 5–7 GB (turn on gradient checkpointing above 7) | 8–14 h (run overnight, resumable) |
| Sampling 854 test days × 16 members × 18 Heun steps | 2–3 GB | 30–60 min |

These are planning estimates. Log real numbers in `docs/COMPUTE.md`. A table of actual compute used is itself good resume material.

---

## 6. Evaluation (build the harness in Week 2, before the models)

All metrics use land cells only, test years 2016–2022, in mm/day.

| Group | Metrics | Question it answers |
|---|---|---|
| Accuracy | RMSE, MAE, bias (ensemble mean for diffusion) | Is the average right? |
| **Probabilistic** | **CRPS** and CRPS skill score vs climatology, **spread–skill ratio**, **rank histogram** | Are the ensembles honest? |
| **Extremes** | Brier score and reliability diagram for P(≥ 64.5 mm) and P(≥ 115.6 mm) (IMD heavy / very-heavy thresholds), ROC-AUC, POD/FAR/CSI at those thresholds | Does it warn about floods? |
| Spatial realism | Radially averaged power spectrum, **Fractions Skill Score** at 25–200 km | Are the fields sharp and correctly structured, or blurry? |
| Climate statistics | Wet-day frequency, mean JJAS total, R95p, dry-spell length, QQ plot vs IMD | Is the long-run climate right? |
| Case studies | Kerala Aug 2018, plus 2 Assam/Bihar events from the test years | Does it work when it matters? |

**Pre-registered success targets.** Write these down in Week 2 and report honestly either way:
1. Diffusion CRPS is lower than the U-Net's (scored as a single member) and than BCSD's.
2. Spread–skill ratio is between 0.8 and 1.2, and the rank histogram is roughly flat.
3. Brier skill score for ≥ 64.5 mm is above 0 relative to climatology, and above the U-Net's.
4. The power spectrum matches IMD at wavelengths under 200 km, where the U-Net drops off.

---

## 7. Ablations (Week 6, at most 6 runs, about 70 MB each)
1. Residual diffusion **vs** direct diffusion (no μ).
2. Without orography and static fields.
3. Without moisture-flux inputs (IVT and moisture divergence), which shows what the physics contributes.
4. Number of sampling steps (8, 18, 32) against CRPS and latency.
5. Ensemble size (2, 4, 8, 16, 32) against CRPS. Expect diminishing returns.
6. Target transform: `log1p` vs `rain^0.25`.

**Optional stretch** (only if the budget allows): 850 hPa wind as an extra input (costs about 25 GB of streaming, about 10 MB on disk), or a pretraining stage on IMD 1951–1980 coarsened to 1.5° ("perfect-model" super-resolution), then fine-tuning on ERA5.

---

## 8. Week-by-week schedule

| Week | Work | Done when |
|---|---|---|
| **1** | Read the CorrDiff and EDM papers; search Google Scholar for "India rainfall downscaling deep learning" and record the closest prior work in `docs/RELATED.md`. Build the data pipeline (§3), the alignment study and the EDA. | Data ≤ 0.5 GB on disk; data card written; alignment choice justified with a plot. |
| **2** | Evaluation harness (all of §6) with unit tests; baselines B0–B2; write the success targets. | `python -m eval --model bcsd` prints the full metric table; tests pass. |
| **3** | Context encoder plus Stage 1 U-Net; training loop with AMP, EMA, resume and budget check. | U-Net beats BCSD on RMSE; peak GPU memory logged; `best_ema_fp16.pt` saved. |
| **4** | EDM residual diffusion: preconditioning, loss, Heun sampler; first full training run overnight. | Samples look like rain (no checkerboards or speckle); validation CRPS below the U-Net's. |
| **5** | Tune σ range, learning rate and EMA; fix calibration (spread–skill); produce test-set ensembles once. | Final model frozen; test metrics written to `results/test_metrics.csv`. |
| **6** | Ablations (§7); power spectra; FSS; case-study figures (Kerala 2018 etc.). | Ablation table and 6–8 publication-quality figures. |
| **7** | Model card; local **Gradio demo** (pick a date → ERA5 input, IMD truth, U-Net, 4 diffusion members, P(≥ 64.5 mm) map); clean-clone reproducibility run. | `python app.py` works offline; a fresh clone reproduces one table from the saved checkpoint. |
| **8** | Technical report (8–10 pages, workshop style), README with headline figure and results table, short demo GIF, resume bullets. | Repo public; report PDF; folder under 3 GB confirmed by `check_budget.py`. |

**Buffer:** if the diffusion run stalls in Week 4, drop to 18 sampling steps and a 20M-parameter model before cutting any evaluation. Evaluation is the part reviewers trust.

---

## 9. Repository layout
```
vrishti-ens/
├── configs/            # YAML: data.yaml, unet.yaml, diffusion.yaml, ablations/*.yaml
├── data/               # git-ignored; ≤ 0.5 GB
├── scripts/            # get_imd.py, get_era5.py, get_static.py, check_budget.py
├── vrishti/
│   ├── data.py         # in-RAM dataset, normalisation, masks
│   ├── models/         # context_encoder.py, unet.py, edm.py
│   ├── train_unet.py
│   ├── train_diffusion.py
│   ├── sample.py
│   └── eval/           # metrics.py (CRPS, Brier, FSS, PSD, rank hist), baselines.py
├── tests/              # grid alignment, mask, transform round-trip, CRPS against a closed-form case
├── notebooks/          # 01_eda, 02_results, 03_case_studies
├── results/            # metrics CSVs, figures
├── checkpoints/        # git-ignored, retention-managed
├── docs/               # DATA_CARD.md, MODEL_CARD.md, RELATED.md, COMPUTE.md, report.pdf
└── app.py              # Gradio demo (runs locally, no account)
```
**Engineering hygiene that reviewers notice:** fixed seeds, a pinned `requirements.txt`, configs saved next to every checkpoint, `pytest` passing, `ruff` clean, and a `Makefile` (or `tasks.py`) with `data`, `train`, `eval` and `demo` targets.

---

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| IMD server unavailable | Retries with backoff and a per-year resumable loop. Start downloading on Day 1. |
| Wrong day alignment between IMD and ERA5 | The explicit correlation study in §3.4, frozen in the data card |
| Small dataset (3,660 days) leads to overfitting | Residual formulation, EMA, early stopping on validation CRPS, a modest model size, and dropout in the U-Net |
| Diffusion produces speckle or checkerboards | Check the EDM preconditioning; use bilinear upsample plus conv instead of transposed conv; raise σ_min; inspect samples every 5k iterations |
| Ensembles too narrow (overconfident) | Track spread–skill from Week 4; tune the σ range and sampling steps; report it honestly if still off |
| Out of GPU memory | Batch 8 with accumulation, then gradient checkpointing, then a 20M-parameter model |
| Over the disk budget | `check_budget.py` guard, retention rules, scoring ensembles in memory |
| The work turns out to be already published | The Week 1 literature check. If close work exists, sharpen the angle: extremes and calibration focus, the 8 GB efficiency story, or the monsoon-specific evaluation. |

---

## 11. Deliverables
1. A public GitHub repo with README (headline figure, results table, one-command reproduction).
2. A technical report (PDF in `docs/`).
3. A data card, model card and compute log.
4. A local Gradio demo and a 20-second GIF in the README.
5. The final checkpoint (`best_ema_fp16.pt`, about 70 MB), attached as a GitHub release asset rather than committed.

---

## 12. Resume bullets (fill in the real numbers at the end)
- Built **Vrishti**, a residual diffusion model (EDM, about 35M parameters) that turns 1.5° ERA5 reanalysis into **16-member 0.25° daily rainfall ensembles** over India, trained on a single 8 GB RTX 4060.
- Reduced CRPS by **X%** versus a deterministic U-Net and **Y%** versus quantile-mapping (BCSD) downscaling on held-out 2016–2022 monsoons, with a spread–skill ratio of **Z**.
- Improved heavy-rain (≥ 64.5 mm/day) Brier skill score from **A** to **B**; reproduced the spatial footprint of the August 2018 Kerala floods.
- Engineered a streaming data pipeline that subsets roughly 17 GB of cloud-hosted ERA5 into a 0.4 GB training set, keeping the whole project under 3 GB.

---

## 13. Key references to read in Week 1
- Kumar et al., 2026, *PrecipCorrDiff: A Deep Learning Framework for Generating 0.0625° High-Resolution IMD Gridded Precipitation Data*, arXiv:2610.19994 (the closest work; read it first).
- Mardani et al., *Residual Corrective Diffusion Modeling for Km-scale Atmospheric Downscaling* (CorrDiff), NVIDIA.
- Karras et al., 2022, *Elucidating the Design Space of Diffusion-Based Generative Models* (EDM).
- Rasp et al., 2023, *WeatherBench 2* (the source of the ERA5 store and evaluation conventions).
- Pai et al., 2014, the IMD 0.25° gridded rainfall dataset paper (*Mausam*).
- Gneiting & Raftery, 2007, *Strictly Proper Scoring Rules* (CRPS and Brier).
- Roberts & Lean, 2008, the Fractions Skill Score.
