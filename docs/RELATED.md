# Related Work

*Week 1 literature check. For each paper: one line on what it does, one line on how Vrishti differs or what we borrow.*

## Closest work

| Paper | What it does | Relation to Vrishti |
|---|---|---|
| Kumar et al. 2026, *PrecipCorrDiff*, [arXiv:2610.19994](https://arxiv.org/pdf/2610.19994) | CorrDiff on IMD 0.25° observed rain (+ ERA5 dew point, orography) → 0.0625°; generated 1975–2023. Reports diffusion beats SRGAN, which is smoother and underestimates heavy rain. Western Ghats case study (2012-09-01). No code found. | Vrishti uses ERA5 atmosphere only (no rain obs at inference), does bias correction + 6× downscaling, adds calibration/extremes evaluation, open code on 8 GB GPU. Outputs for 2014–2018 are public, but they start from IMD observations, so scores are not comparable. |
| Research Square preprint [rs-10772032](https://www.researchsquare.com/article/rs-10772032/v1) (2026, not peer-reviewed) | Diffusion vs conditional flow matching for *high-ratio* precipitation downscaling over India; frames sampling cost vs ensemble size as the open trade-off | **Closest new neighbour; read in full.** If it uses reanalysis inputs, sharpen Vrishti's angle on calibration at IMD heavy-rain thresholds, residual (CorrDiff) design and the 8 GB budget. Our sampling-steps and ensemble-size ablations (§7.4–5) speak directly to its trade-off. |

## Deep learning downscaling over India (deterministic / GAN)

| Paper | What it does | Relation |
|---|---|---|
| Kumar et al., *Deep-learning based down-scaling of summer monsoon rainfall data over Indian region* ([arXiv:2011.11313](https://arxiv.org/pdf/2011.11313), TAAC) | SRCNN, stacked SRCNN, DeepSD at 4× on IMD/TRMM, also applied to ERA5; DeepSD best | Deterministic CNN; no ensembles or calibration. Names spatial discontinuity of rain as the main obstacle |
| Kumar et al., *On the modern deep learning approaches for precipitation downscaling* ([arXiv:2207.00808](https://arxiv.org/pdf/2207.00808)) | DeepSD, ConvLSTM, U-Net, SRGAN vs IMD; SRGAN best | Motivates our U-Net Stage 1 as a strong deterministic baseline |
| Murukesh et al. 2023 (SRGAN vs BCSD over India, [EMSE](https://eprints.soton.ac.uk/507636/1/s40808-023-01899-9_7_.pdf)) | SRGAN benchmarked against BCSD | Supports including BCSD (B2) as the classical baseline |

## Generative downscaling elsewhere

| Paper | Notes |
|---|---|
| Conditional diffusion downscaling + bias correction of ESM precipitation, 1°×1.25° → 0.25° ([arXiv:2404.14416](https://arxiv.org/pdf/2404.14416v2)) | Same "bias-correct + downscale" setting as Vrishti, but global and not monsoon-focused |
| *Generating realistic global precipitation fields from modelled atmospheric circulation* ([arXiv:2504.00307](https://arxiv.org/pdf/2504.00307)) | Diffusion ensembles of 0.25° precipitation from circulation; checks spread against downscaling uncertainty: the same calibration question we ask |
| GMD 2026 intercomparison of generative models for precipitation super-resolution ([gmd-19-7545-2026](https://gmd.copernicus.org/articles/19/7545/2026/gmd-19-7545-2026.xml)) | DDPM gives the most coherent structure and natural ensemble spread, at higher cost; US domain |

## Classical bias correction over India

| Paper | Notes |
|---|---|
| Mishra et al. 2020, bias-corrected CMIP6 for South Asia ([Sci. Data](https://link.springer.com/10.1038/s41597-020-00681-1), [arXiv:2006.12976](https://arxiv.org/pdf/2006.12976)) | Empirical quantile mapping at daily 0.25° against IMD; clamps out-of-range values to training extremes. **Template for our B2 baseline** |

## Method foundations

| Paper | Borrowed |
|---|---|
| Mardani et al., *Residual Corrective Diffusion Modeling for Km-scale Atmospheric Downscaling* (CorrDiff) | Regression + residual diffusion two-stage design |
| Karras et al. 2022, *Elucidating the Design Space of Diffusion-Based Generative Models* (EDM) | Preconditioning, log-normal σ, Heun sampler |
| Rasp et al. 2023, *WeatherBench 2* | ERA5 store, evaluation conventions |

## Data

| Paper | Notes |
|---|---|
| Pai et al. 2014, *Mausam* — IMD 0.25° gridded rainfall | Target dataset; gauge network, interpolation method |

## Evaluation

| Paper | Used for |
|---|---|
| Gneiting & Raftery 2007, *Strictly Proper Scoring Rules* | CRPS, Brier |
| Roberts & Lean 2008 | Fractions Skill Score |

## To search (Week 1)

- [x] "India rainfall downscaling deep learning IMD ERA5"
- [x] "Indian monsoon precipitation diffusion model downscaling ensemble"
- [x] "PrecipCorrDiff IMD 0.0625"
- [x] "statistical downscaling India quantile mapping IMD CMIP6"
- [x] rs-10772032: perfect-model (coarsened MSWX, no reanalysis inputs); code and weights stated public
- [x] PrecipCorrDiff outputs: 2014–2018 on Zenodo without sign-up; not a fair comparison (RELEASE_CHECKS.md §3)

## Findings log

- **2026-12-08** — Four web searches (above). No prior work found that combines (a) ERA5 atmosphere-only inputs, (b) residual diffusion ensembles, (c) calibration evaluated at IMD heavy-rain thresholds, over India. The angle stands. **Watch item:** rs-10772032 (diffusion vs flow matching over India) may overlap on (b); if so, lead with calibration/extremes and the 8 GB efficiency story (plan §10, last row).
