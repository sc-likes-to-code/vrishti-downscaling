# Pre-registered Success Targets

*Written before any deep model is trained. Report honestly either way.*

**Frozen on:** 2026-12-08 (end of Phase 2, before Stage 1 training). Any later change must be logged in DECISIONS.md with a reason, and the original wording kept here.

Scope: land cells only (4,964), **test years 2016–2022 (JJAS, 854 days)**, mm/day, computed by `python -m vrishti.eval --split test --final`.
The diffusion model is selected on validation CRPS (2011–2015) and the test set is scored once.

| # | Target | Metric key(s) in `results/metrics_test.csv` | Pass condition |
|---|---|---|---|
| 1 | Diffusion ensemble CRPS beats the U-Net and BCSD | `crps` | diffusion < U-Net (single member, CRPS = MAE) **and** diffusion < `bcsd` |
| 2 | Ensembles are calibrated | `spread_skill`, `rank_flatness` | 0.8 ≤ spread_skill ≤ 1.2 **and** rank_flatness ≤ 0.25 (roughly flat) |
| 3 | Heavy-rain probabilities have skill | `bss_vs_clim_ens_64.5mm` | > 0 (vs the 30-member climatological ensemble) **and** greater than the U-Net's |
| 4 | Realistic fine-scale structure | `psd_logratio_lt200km` | \|value\| ≤ 0.15 (within ~±40% of IMD power on average below 200 km) **and** closer to 0 than the U-Net's |

## Definitions (as implemented in `vrishti/eval/metrics.py`)

- **CRPS:** fair ensemble CRPS (Ferro 2014); equals MAE for one member.
- **Spread–skill:** √((M+1)/M) · RMS spread / RMSE of the ensemble mean (Fortin et al. 2014).
- **Rank flatness:** mean |(M+1)·freq − 1| over rank-histogram bins, ties broken at random; 0 = flat.
- **BSS vs climatological ensemble:** 1 − BS_model / BS_clim_ens at 64.5 mm/day, with P = fraction of members ≥ threshold.
- **PSD log-ratio:** mean log10(P_model / P_IMD) over wavelengths < 200 km, Hann-windowed 2-D FFT on the largest all-land rectangle, averaged over members.

## Baseline reference (validation 2011–2015)

From `results/metrics_val.csv` (610 days). These set the bar the deep models must clear.

| Metric | clim_mean | clim_ens (30 members) | bilinear | bcsd |
|---|---|---|---|---|
| RMSE | 15.21 | 15.41 | **13.47** | 15.28 |
| CRPS (= MAE if deterministic) | 8.04 | **5.05** | 6.67 | 6.70 |
| Spread–skill | — | 1.01 | — | — |
| Brier, ≥ 64.5 mm | 0.0147 | **0.0144** | 0.0149 | 0.0205 |
| AUC, ≥ 64.5 mm | 0.50 | **0.67** | 0.56 | 0.66 |
| CSI, ≥ 64.5 mm | 0.005 | 0.001 | 0.111 | **0.192** |
| PSD log-ratio < 200 km | −1.91 | **+0.15** | −2.33 | −0.75 |
| FSS 64.5 mm @ 194 km | 0.008 | 0.106 | 0.407 | **0.536** |
| q99 ratio (model/IMD) | 0.41 | 1.01 | 0.67 | **1.03** |

**Stage 1 U-Net (validation, 2026-12-08):** RMSE **12.46**, CRPS (= MAE) **5.08**, bias −2.53, BSS(64.5 mm) vs clim_ens **+0.055**, CSI(64.5 mm) 0.138, PSD log-ratio −1.81, q99 ratio 0.58. These are the U-Net numbers that targets 1, 3 and 4 compare against (on test).

**Reading:** the 30-member climatological ensemble has the lowest CRPS of all baselines (5.05): deterministic baselines pay the full MAE, ensembles do not. So a useful diffusion model must beat **5.05** on validation CRPS, a stricter bar than target 1's BCSD (6.70). Bilinear ERA5 is accurate on average but far too smooth (PSD −2.3) and drizzly; BCSD fixes the rain distribution (q99 1.03) and gives the best heavy-rain CSI, but is still spatially smooth (PSD −0.75) and its 0/1 probabilities give a poor Brier score.

## Rules

- The test set is scored once, after the model is frozen on validation CRPS.
- Changing a target after seeing test results is not allowed; if a target was badly chosen, say so in the report.

## Test results (2016–2022, scored once on 2026-12-09)

Primary = default deterministic Heun sampler, 18 steps, 16 members (D017). From `results/metrics/test_*.json`; BSS is computed against the 30-member climatological ensemble on the same days.

| Metric | clim_mean | clim_ens | bilinear | bcsd | U-Net | **Diffusion (primary)** |
|---|---|---|---|---|---|---|
| CRPS (= MAE if deterministic) | 8.15 | 5.24 | 6.78 | 6.74 | 5.17 | **3.89** |
| RMSE | 15.57 | 15.74 | 13.58 | 14.96 | 12.55 | **12.29** |
| Bias | −0.31 | −0.31 | +0.51 | +0.42 | −2.87 | −1.66 |
| Spread–skill | — | 0.99 | — | — | — | 0.76 |
| Rank flatness | — | 0.03 | — | — | — | 0.12 |
| BSS (64.5 mm) vs clim_ens | −0.04 | 0 | −0.04 | −0.33 | +0.07 | **+0.20** |
| AUC (64.5 mm) | 0.50 | 0.69 | 0.56 | 0.67 | 0.58 | **0.81** |
| CSI (64.5 mm) | 0.006 | 0.001 | 0.103 | **0.210** | 0.155 | 0.152 |
| PSD log-ratio < 200 km | −1.86 | +0.20 | −2.40 | −0.87 | −1.84 | **+0.12** |
| FSS 64.5 mm @ 28 km | 0.013 | 0.057 | 0.181 | **0.342** | 0.263 | 0.256 |
| q99 ratio | 0.40 | 0.98 | 0.64 | 0.98 | 0.56 | 0.81 |

| # | Target | Result | Verdict |
|---|---|---|---|
| 1 | CRPS beats U-Net and BCSD | 3.89 vs 5.17 (U-Net), 6.74 (BCSD); CRPSS vs clim_ens +0.26 | **Pass** |
| 2 | Calibrated ensemble | spread–skill 0.76 (needs ≥ 0.8); rank flatness 0.12 (≤ 0.25) | **Fail** (under-dispersed) |
| 3 | Heavy-rain probability skill | BSS +0.20 > 0 and > U-Net's +0.07 | **Pass** |
| 4 | Realistic fine-scale structure | PSD +0.12, within ±0.15 and far closer to 0 than U-Net's −1.84 | **Pass** |

**Three of four targets pass.** Target 2 fails as predicted from validation (0.75 there): the ensemble is about 25% too narrow, so its p10–p90 ranges should be read as too confident. The sampler cannot fix this without breaking target 4 (D016). Other honest caveats: the diffusion model is drier than IMD (bias −1.7 mm/day, seasonal total −203 mm, q99 ratio 0.81), and BCSD still has the best single-threshold CSI and FSS at 64.5 mm, because it reproduces the rain distribution exactly while the diffusion members under-produce the heaviest days.

### Pre-declared secondary: `s_noise` 1.22 (D017)

Scored once on the same test days. Reported for comparison only; the primary above is the headline result.

| Metric | Primary | s_noise 1.22 |
|---|---|---|
| CRPS | 3.89 | 3.91 |
| Spread–skill / rank flatness | 0.76 / 0.12 | **1.03 / 0.06** |
| BSS (64.5 mm) vs clim_ens | +0.20 | +0.19 |
| AUC (64.5 mm) | 0.81 | 0.84 |
| PSD log-ratio < 200 km | **+0.12** | +0.49 |
| Seasonal total bias (mm) | −203 | −164 |
| q99 ratio | 0.81 | 0.94 |

Targets: 1 pass, 2 **pass**, 3 pass, 4 **fail** (PSD +0.49). The trade-off from validation (D016) holds on test: extra sampler noise makes the spread honest and the heavy tail more realistic, at the cost of excess fine-scale speckle. No single sampler setting passes all four targets.
