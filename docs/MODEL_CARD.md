# Model Card — Vrishti

*Version 2 (December 2026): the final model is now the fourth-root model; the version 1 model is kept as the old model (D026).*

*All numbers are measured; sources are linked.*

## 1. Summary

| | |
|---|---|
| What it does | Turns coarse ERA5 weather fields (1.5°) into 16 possible daily rainfall maps at 0.25° (about 28 km) over India |
| Season and area | June to September; the 4,964 Indian land cells of the IMD grid |
| Model | U-Net first guess (25.2M parameters) + residual diffusion model (27.4M), EDM formulation |
| Trained on | 1981–2010, on one NVIDIA RTX 4060 8GB GPU (laptop) |
| Final model | Fourth-root: `checkpoints/unet_pow025` + `checkpoints/diffusion_pow025`, 12 sampling steps |
| Headline result | On unseen 2023–2025: CRPS 3.82 mm/day, 25% below its own U-Net and 45% below BCSD. **All four pre-registered targets pass.** (18 steps; 12 steps also passes, CRPS 3.81) |
| Old model | Log: `checkpoints/unet_old` + `checkpoints/diffusion_old`. Three of four targets; ensemble calibration fails |
| Status | Research prototype. Not a forecast system, not for warnings or safety decisions |

## 2. Intended use

**Suitable for:** research on downscaling and ensemble rainfall; teaching; studying past monsoon days, and as a benchmark against IMD rainfall.

**Not suitable for:**
- **Forecasts, flood warnings or any safety decision.** The model runs after the fact on ERA5 reanalysis, and it underestimates the most extreme days.
- **Engineering design values or insurance limits.** Heavy-rain amounts are biased low.
- **Single points or sub-daily rain.** Each cell is a 0.25° average over 24 hours.
- **Other seasons, regions or input sources** (for example live forecast models or climate projections). None have been tested.
- **Commercial use,** until the IMD data terms are checked (section 8).

## 3. Inputs and outputs

- **Input:** eight ERA5 variables on a 31 × 31 grid at 1.5° (lat 0–45, lon 58.5–103.5), at four 6-hourly steps: 12 and 18 UTC on day d−1, 00 and 06 UTC on day d. Variables: 6 h precipitation, total column water vapour, integrated vapour transport, total column water, sea-level pressure, 10 m winds (two components), 2 m temperature. Plus 0.25° terrain height, terrain variability, land–sea mask, IMD land mask and day of year.
- **Output:** rain in mm for the IMD day (24 h ending 08:30 IST) on a 136 × 136 grid at 0.25°, lat 6.5–40.25, lon 66.5–100.25, blank outside Indian land. One U-Net map and any number of ensemble members (16 by default).

```python
from vrishti.predict import Downscaler
unet_mm, members_mm = Downscaler()("2018-08-16", steps=12, n_members=16)   # (1, 136, 136), (1, 16, 136, 136)
```

The date must be in the prepared `data/` folder (JJAS 1981–2022, plus 2023–2025 from `scripts/get_era5_arco.py`). `Downscaler(name="diffusion_old")` loads the old model.

## 4. Training

The two models differ only in the rainfall transform. Selected on 2011–2015: final U-Net epoch 16, final diffusion step 5,000.

| | U-Net | Diffusion |
|---|---|---|
| Learns | Transformed rainfall | What the frozen U-Net gets wrong |
| Loss | Masked mean squared error | EDM denoising loss on land cells |
| Target transform | Final: fourth root of rain. Old: log(1 + rain). Both standardised with 1981–2010 land statistics | same |
| Selected on 2011–2015 | RMSE (epoch 16) | CRPS (step 5,000) |
| Wall-clock / peak GPU memory (final) | 74 min / 4.8 GiB | 156 min / 5.8 GiB |

Sampling: deterministic Heun, 18 steps for the reported test scores. A 16-member day takes about 7 s at 18 steps and under 5 s at 12, after loading.

## 5. Test results

### Final model (2023–2025, 366 days, scored once)

| Metric | BCSD | U-Net (fourth-root) | Old model | **Final, 18 steps** | Final, 12 steps |
|---|---|---|---|---|---|
| CRPS, mm/day (lower is better) | 6.97 | 5.12 | 3.89 | **3.82** | 3.81 |
| Bias, mm/day | +1.01 | −3.01 | −1.63 | **−1.02** | −0.87 |
| Spread–skill (target 0.8–1.2) | – | – | 0.76 | **0.83** | 0.88 |
| Heavy-rain Brier skill (≥ 64.5 mm) | −0.40 | +0.08 | +0.20 | **+0.21** | +0.21 |
| Heavy-rain CSI | **0.226** | 0.191 | 0.167 | 0.194 | 0.194 |
| Fine-scale power, log-ratio (0 = observed) | −1.07 | −1.96 | −0.08 | **−0.06** | 0.00 |
| 99th-percentile rain ÷ observed | 1.05 | 0.61 | 0.81 | **0.88** | 0.91 |

The rules were fixed before any forecast for these years existed. Details and caveats: [FRESH_TEST.md](FRESH_TEST.md).

### Old model (2016–2022, 854 days, scored once)

| Metric | ERA5 bilinear | BCSD | U-Net | **Diffusion** |
|---|---|---|---|---|
| CRPS, mm/day (lower is better) | 6.78 | 6.74 | 5.17 | **3.89** |
| RMSE, mm/day | 13.58 | 14.96 | 12.55 | **12.29** |
| Bias, mm/day | +0.51 | **+0.42** | −2.87 | −1.66 |
| Heavy-rain Brier skill (≥ 64.5 mm) | −0.04 | −0.33 | +0.07 | **+0.20** |
| Heavy-rain CSI | 0.103 | **0.210** | 0.155 | 0.152 |
| Fine-scale power, log-ratio (0 = observed) | −2.40 | −0.87 | −1.84 | **+0.12** |
| 99th-percentile rain ÷ observed | 0.64 | **0.98** | 0.56 | 0.81 |

Single-map methods are scored with CRPS equal to their mean absolute error, so part of the ensemble's CRPS advantage comes from being an ensemble. Against the fairer reference, a 30-member climatological ensemble (5.24), diffusion is 26% better.

| Pre-registered target | Result | Verdict |
|---|---|---|
| CRPS beats U-Net and BCSD | 3.89 against 5.17 and 6.74 | Pass |
| Calibrated: spread–skill 0.8–1.2, rank flatness ≤ 0.25 | 0.76 and 0.12 | **Fail** |
| Heavy-rain probability skill above 0 and above U-Net | +0.20 against +0.07 | Pass |
| Fine-scale power within ±0.15 | +0.12 | Pass |

Definitions and full tables: [SUCCESS_TARGETS.md](SUCCESS_TARGETS.md). Ablations: [DECISIONS.md](DECISIONS.md), D020.

## 6. Known weaknesses

The final model is still too dry (−1.0 mm/day), too low on the wettest days (12% at the 99th percentile) and slightly too confident. The detailed figures below were measured on the **old model** in 2016–2022; the same kinds of weakness should be expected of the final model.

- **Too dry.** Test bias is −1.66 mm/day, about 203 mm per season.
- **Underestimates extremes.** The 99th percentile is 81% of observed. In three flood cases (Kerala 2018, Assam–Meghalaya 2022, Bihar 2019) all four saved members had less rain than observed; for Kerala, 39–54 mm against 71 mm. If heavy rain is called only when at least half the members show it, about 84% of heavy-rain cells are missed (U-Net: 83%).
- **Too confident.** The spread is about 24% too small. Rain exceeds every member 9.7% of the time, against 5.9% for a calibrated ensemble. Read p10–p90 ranges as too narrow.
- **Texture is right only on average.** Fields are slightly too smooth at 150–500 km and too noisy below 100 km, with about twice the observed power at the finest scale.
- **BCSD is better at some things.** It has better heavy-rain CSI, better heavy-rain placement (FSS) and a better overall rain distribution.
- **Uneven truth data.** IMD gauges are sparse in the Himalaya and the north-east, so scores there compare against interpolated values.
- **Tied to ERA5.** The model has learned ERA5's particular errors.
- **One training run.** Seed-to-seed variation has not been measured.

## 7. Choosing a sampler

**Final model: 12 steps** (recommended by the 2023–2025 rules; demo default). The table below is for the old model.

| Setting | Spread–skill | Fine-scale power | Use |
|---|---|---|---|
| 18 steps (default) | 0.76 | +0.12 (test) | Matches the reported test scores |
| **12 steps** | 0.80 | +0.11 (validation subset) | **Recommended; demo default.** Faster; just reaches the calibration target |

12 steps was chosen on validation after the test set had been scored, so it has no test result (D019). Its settings meet the target only marginally.

## 8. Data, licences and attribution

- **ERA5** (Copernicus Climate Change Service), through WeatherBench 2. CC-BY 4.0: credit is required.
- **IMD gridded rainfall** (Pai et al. 2014). IMD's site says its data should not be reproduced without prior permission ([RELEASE_CHECKS.md](RELEASE_CHECKS.md)). No IMD data is in this repository. **Whether weights trained on it may be shared has not been confirmed;** this must be checked before any public release (Roadmap, Phase 8).
- **Code and weights:** MIT for code, CC BY-NC 4.0 for weights (D027). The weights are not released until IMD replies.

Details: [DATA_CARD.md](DATA_CARD.md).

## 9. Reproducing the numbers

Set up as in the [README](../README.md), put the checkpoints in `checkpoints/`, then:

```powershell
python scripts/reproduce.py                 # full validation table, about 65 min on the GPU
python scripts/reproduce.py --no-diffusion  # baselines and U-Net, under a minute
python scripts/reproduce.py --old           # the old model
```

It checks the checkpoint hashes, re-scores the 2011–2015 validation years and compares every number with the committed one. It does not re-score the test years, which are used once.

Fresh clones reproduced all 37 numbers with no difference, for both the **old model** (2026-12-10, in a new environment) and the **final model** (2026-12-11, in the existing environment; `results/reproduction_val_final.csv`). Both runs were on the training PC; other GPUs may differ slightly, so the check allows 0.5%. Most of the data was copied rather than downloaded again (DECISIONS.md, D022).
