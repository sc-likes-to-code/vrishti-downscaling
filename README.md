<div align="center">

# Vrishti (वृष्टि)

### Coarse weather in, 16 detailed rainfall maps out

Daily monsoon rainfall over India, from 1.5° (about 165 km) to 0.25° (about 28 km), with its uncertainty.

![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)
![Trained on](https://img.shields.io/badge/trained_on-one_RTX_4060_8GB-76B900?logo=nvidia&logoColor=white)
![Code licence](https://img.shields.io/badge/code-MIT-blue)

[Results](#results) · [How it works](#how-it-works) · [Known weaknesses](#known-weaknesses) · [Run it](#setup-windows-powershell)

</div>

---

| **3.82 mm/day** | **28% better** | **4 of 4** | **366 days** |
|:-:|:-:|:-:|:-:|
| ensemble error (CRPS) | than an ensemble of past years | targets set in advance, passed | tested, 2023–2025, unused in training |

A coarse weather map is consistent with many detailed ones. So Vrishti (Sanskrit for *rain*) does not give one answer: it gives 16 possible maps for each day, and the differences between them show how unsure it is.

![Three maps of India for 9 July 2023: the coarse ERA5 rainfall input, one detailed Vrishti map, and Vrishti's chance of heavy rain.](release/example.png)

*The north India floods of 9 July 2023, a day unused in training. This is one of its better days.*

> **Not a forecast.** Vrishti works on past days, and underestimates the most extreme rain. Do not use it for warnings or safety decisions.

## Results

Scored on the 2023–2025 monsoons (366 days). Those years were not used for training, and the rules were fixed before any forecast for them was made.

| | ERA5, interpolated | BCSD | U-Net alone | **Vrishti** |
|---|--:|--:|--:|--:|
| Overall error, CRPS (mm/day, lower is better) | 6.86 | 6.97 | 5.12 | **3.82** |
| Spread–skill (1 is ideal, below 1 is overconfident) | – | – | – | **0.83** |
| Heavy-rain probability skill, BSS (above 0 is useful) | −0.04 | −0.40 | +0.08 | **+0.21** |
| Fine-scale detail (0 is ideal) | −2.50 | −1.07 | −1.96 | **−0.06** |
| Heavy-rain placement, CSI (higher is better) | 0.120 | **0.226** | 0.191 | 0.194 |
| Average bias (mm/day, 0 is ideal) | **+0.75** | +1.01 | −3.01 | −1.02 |

**Vrishti passes all four targets set in advance** ([targets](docs/SUCCESS_TARGETS.md), [test](docs/FRESH_TEST.md)). An earlier version passed three of four on 2016–2022.

BCSD is a standard statistical correction of ERA5. Heavy rain means at least 64.5 mm in a day. Single maps have no spread, so part of Vrishti's lead in CRPS comes from being an ensemble. Against a fairer rival, an ensemble of past years' rainfall (CRPS 5.33), it is 28% better.

## How it works

```mermaid
flowchart LR
    A["ERA5 weather<br/>1.5° grid"] --> U["U-Net<br/>one smooth best guess"]
    T["Terrain and land mask"] --> U
    U --> D["Diffusion model<br/>16 random corrections"]
    D --> M["16 rainfall maps<br/>0.25° grid"]
    M --> P["Chance of heavy rain<br/>and uncertainty"]
```

1. **A U-Net makes one smooth best guess** from ERA5 weather and the terrain.
2. **A diffusion model adds 16 random corrections** for what the U-Net cannot know. This brings back realistic detail and shows the uncertainty.

The models were trained on 1981–2010. More in the [model card](docs/MODEL_CARD.md).

## Known weaknesses

- **Too dry:** about 1 mm/day on average, and more on the wettest days.
- **Can miss a disaster:** on the day of the 2024 Wayanad landslides, northern Kerala averaged 92 mm of rain. The four saved Vrishti maps gave 28–40 mm.
- **Slightly overconfident:** its 16 maps do not differ quite enough.
- **Placing heavy rain:** BCSD is better at this.
- **Slightly optimistic scores:** 2023–2025 was also used to choose between the old and new versions.

The [model card](docs/MODEL_CARD.md) has the full list.

## Setup (Windows, PowerShell)

The Python environment lives **outside** the project folder (PyTorch alone would exceed the project's 5 GB limit).

```powershell
py -3.13 -m venv E:\venvs\vrishti
E:\venvs\vrishti\Scripts\Activate.ps1
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # CUDA build: everything heavy runs on the GPU
pip install -r requirements.txt
pip install -e .
```

## Get the data

No sign-ups needed. Raw data is streamed and subset on the fly; only the processed ~0.4 GB is kept.

```powershell
python scripts/check_budget.py
python scripts/get_static.py
python scripts/get_imd.py --start 1981 --end 2022
python scripts/get_era5.py --start 1981 --end 2022    # ~17 GB network, run overnight; resumable
python scripts/get_imd.py --start 2023 --end 2025 --out data/imd_fresh.zarr   # optional: the 2023-2025 test
python scripts/get_era5_arco.py --start 2023 --end 2025                        # optional, ~1.5 h
```

## Score the models (GPU)

```powershell
python -m vrishti.eval --model all            # validation split; prints the metric table
python -m vrishti.eval --model bcsd
python -m pytest -q
```

## Run the demo

Needs `data/` and the trained checkpoints: `unet_pow025` and `diffusion_pow025` (final model), `unet_old` and `diffusion_old` (old model), all in `checkpoints/`.

```powershell
python app.py        # then open http://127.0.0.1:7860
```

## Reproduce the scores

```powershell
python scripts/reproduce.py --no-diffusion   # baselines and U-Net, under a minute
python scripts/reproduce.py                  # adds the diffusion ensemble, about 65 min
```

This uses the 2011–2015 validation years. From a fresh copy on the same PC, all 37 numbers matched exactly, for both the final model ([results](results/reproduction_val_final.csv)) and the old one (`--old`, [results](results/reproduction_val.csv)).

## Layout

```
configs/    YAML configs
data/       processed data (git-ignored, ≤ 0.5 GB)
scripts/    download + budget scripts
vrishti/    package: grids, data, models, eval
tests/      pytest
notebooks/  EDA, results, case studies
results/    metrics, figures
checkpoints/ (git-ignored, retention-managed)
docs/       cards, logs, report
```

## Documents

| File | What it covers |
|---|---|
| [Report source](docs/overleaf) | LaTeX text of the technical report, without its figures |
| [Model card](docs/MODEL_CARD.md) | What the model is for, results, weaknesses |
| [Data card](docs/DATA_CARD.md) | Data sources, grids, quality checks |
| [Success targets](docs/SUCCESS_TARGETS.md) and [2023–2025 test](docs/FRESH_TEST.md) | Targets and rules, fixed in advance |
| [Related work](docs/RELATED.md) | Earlier studies. Closest: *PrecipCorrDiff* (arXiv:2610.19994) |
| [Compute](docs/COMPUTE.md) | Training time, GPU memory, disk use |
| [Roadmap](docs/ROADMAP.md), [decisions](docs/DECISIONS.md), [original plan](docs/rainfall-downscaling-plan.md) | How the project was built |

## Data credits

- **Rainfall observations:** India Meteorological Department (IMD) gridded daily rainfall.
- **Weather input:** ERA5, Copernicus Climate Change Service (CC BY 4.0). Contains modified Copernicus Climate Change Service information; neither the European Commission nor ECMWF is responsible for any use of it.

## Licences

Code: [MIT](LICENSE). Models: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), free to use and adapt with credit, not for commercial use.
