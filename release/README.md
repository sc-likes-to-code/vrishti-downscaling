---
license: cc-by-nc-4.0
language:
- en
tags:
- climate
- weather
- downscaling
- precipitation
- diffusion
- india
- monsoon
---

# Vrishti: detailed monsoon rainfall maps for India

Vrishti turns coarse ERA5 weather data (1.5°, about 165 km) into **16 possible daily rainfall maps of India at 0.25°** (about 28 km). The differences between the maps show how uncertain the answer is. It covers 1 June to 30 September.

![Three maps of India for 9 July 2023: the coarse ERA5 rainfall input, one detailed Vrishti map, and Vrishti's chance of heavy rain. All show the heaviest rain over north India.](example.png)

> **Not a forecast.** Vrishti works on past days, and underestimates the most extreme rain. Do not use it for warnings, safety decisions or engineering design.

## Run it

You need Python 3.13 (the version tested) and about 6 GB of disk space. An NVIDIA graphics card with 4 GB or more is best.

1. **Download all the files** on this page into one folder, and open a terminal there.
2. **Install PyTorch.** For an NVIDIA card:
   ```
   pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
   ```
   Without one: `pip install torch`
3. **Install the rest:**
   ```
   pip install -r requirements.txt
   ```
4. **Make maps for any past monsoon day:**
   ```
   python predict.py 2023-07-09
   ```
   No NVIDIA card? Add `--cpu`. A day then takes a few minutes.

Each new day downloads about 120 MB of ERA5 data, with no account needed, and takes about a minute. ERA5 runs a few days to a week behind today.

**What you get,** in the `maps` folder:

| File | Contents |
|---|---|
| `vrishti_2023-07-09.png` | A picture like the one above |
| `vrishti_2023-07-09.nc` | NetCDF data: `rain` (16 maps, mm/day), `unet` (one smooth best guess), `chance_heavy` (% of maps with at least 64.5 mm) |

**To check it works:** for 9 July 2023, the average over India should be 11.7 to 14.1 mm across the 16 maps. Other hardware gives slightly different maps.

Options: `--seed 1` for different random maps, `--members 32` for more, `--out folder` to save elsewhere, several dates at once.

## How good is it?

Scored on the 2023–2025 monsoons (366 days), which were not used for training:

| | ERA5, interpolated | BCSD | U-Net alone | **Vrishti** |
|---|--:|--:|--:|--:|
| Overall error, CRPS (mm/day, lower is better) | 6.86 | 6.97 | 5.12 | **3.81** |
| Spread–skill (1 is ideal, below 1 is overconfident) | – | – | – | **0.88** |
| Heavy-rain probability skill, BSS (above 0 is useful) | −0.04 | −0.40 | +0.08 | **+0.21** |
| Heavy-rain placement, CSI (higher is better) | 0.120 | **0.226** | 0.191 | 0.194 |
| Average bias (mm/day, 0 is ideal) | **+0.75** | +1.01 | −3.01 | −0.87 |

These are for the default 12 sampling steps. BCSD is a standard statistical correction of ERA5. Heavy rain means at least 64.5 mm in a day. Single maps have no spread, so part of the CRPS lead comes from being an ensemble; against an ensemble of past years' rainfall (5.33), Vrishti is 28% better.

## Known weaknesses

- **Too dry:** about 0.9 mm/day on average, and more on the wettest days.
- **Can miss a disaster:** on the day of the 2024 Wayanad landslides, northern Kerala averaged 92 mm of rain. Four saved maps gave 28–40 mm.
- **Slightly overconfident:** the maps do not differ quite enough.
- **Placing heavy rain:** BCSD is better at this.
- **Slightly optimistic scores:** 2023–2025 was also used to choose between two versions of the model.
- **Tied to ERA5:** not tested on forecasts, climate projections, other seasons or other regions.

## The model

A U-Net (25.2 million parameters) makes one smooth best guess. A diffusion model (27.4 million) then adds random corrections for what the U-Net cannot know. Both were trained on the monsoons of 1981–2010, on one NVIDIA RTX 4060 8GB laptop GPU.

## Licences and credits

- **Models** (`unet.pt`, `diffusion.pt`): [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Free to use and adapt with credit, not for commercial use.
- **Code:** MIT. See `LICENSE.txt`.
- **Rainfall used for training:** India Meteorological Department gridded rainfall (Pai et al., 2014, *Mausam* 65(1), 1–18). No rainfall records are included here.
- **Weather input and terrain:** ERA5, Copernicus Climate Change Service (CC BY 4.0). Contains modified Copernicus Climate Change Service information; neither the European Commission nor ECMWF is responsible for any use of it.

Made by Shourjya Chakraborty, 2026.
