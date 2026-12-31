# Data Card — Vrishti training data

*Status: complete for Phase 1 (2026-12-08). Normalisation stats (§7) are computed in Phase 3.*

## 1. Summary

| | |
|---|---|
| Task | ERA5 (1.5°) → IMD gridded daily rainfall (0.25°), Indian summer monsoon (JJAS) |
| Period | 1981–2022, June–September only |
| Splits | Train 1981–2010 · Val 2011–2015 · Test 2016–2022 (blocked by year) |
| Processed size on disk | **~560 MB**: ERA5 528 MB, IMD 31 MB, static 0.1 MB (plan budget ≤ 0.5 GB; slightly over because float32 ERA5 compresses poorly; fine within the 5 GB cap) |

## 2. Sources

### 2.1 Target — IMD daily gridded rainfall (0.25°)
- Producer: India Meteorological Department, Pune. Pai et al. (2014), *Mausam* 65(1).
- Access: anonymous form at `https://imdpune.gov.in/cmpg/Griddata/rainfall.php` via `imdlib` 0.4.0. All 42 years downloaded 2026-12-08, ~10–20 s per year, no failures.
- Native grid: lon 66.5→100.0, lat 6.5→38.5, step 0.25 → 135 lon × 129 lat. Missing value −999.
- Day definition: 24 h accumulation ending **08:30 IST (03:00 UTC)** on the stated date.
- Licence/terms: the IMD Pune site disclaimer says its data should not be reproduced without prior permission; other IMD terms restrict commercial reproduction only ([RELEASE_CHECKS.md](RELEASE_CHECKS.md)). Vrishti is non-commercial research; raw IMD files are not redistributed.

### 2.2 Inputs — ERA5 via WeatherBench 2 (1.5°, 6-hourly)
- Store: `gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr` (anonymous).
- Variables: `total_precipitation_6hr` (m → mm), `total_column_water_vapour`, `integrated_vapor_transport`,
  `total_column_water` (replaces moisture divergence, D005), `mean_sea_level_pressure`, `10m_u_component_of_wind`,
  `10m_v_component_of_wind`, `2m_temperature`.
- Stored window per year: 05-30 00 UTC → 10-01 18 UTC (halo so every alignment candidate is computable; the plan said 05-31, which misses the d−1 window for June 1).
- Timestamp convention: `total_precipitation_6hr` at time *t* is taken to cover *t−6h → t* (WeatherBench 2 convention). Consistent with the alignment study (§4), where the peak lands 3 h from IMD's cut-off.
- Stored: 42 years × 500 steps = 21,000 steps, 31 × 31, float32, dims (time, latitude, longitude). Zero NaNs in every variable.

### 2.3 Static — ERA5 0.25° invariants
- Store: `gs://weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr`.
- Fields: `geopotential_at_surface`, `standard_deviation_of_orography`, `land_sea_mask`.

## 3. Grids

| Role | Box | Resolution | Shape (lat × lon) |
|---|---|---|---|
| Coarse input | lat 0→45, lon 58.5→103.5 | 1.5° | 31 × 31 |
| Target | lat 6.5→40.25, lon 66.5→100.25 | 0.25° | 136 × 136 |
| Static | same as target | 0.25° | 136 × 136 × 3 |

Padding: IMD's 129 × 135 is padded with 7 rows north and 1 column east (NaN, masked). Latitude ascending everywhere.

## 4. Time alignment (IMD day ↔ ERA5 window) — FROZEN (D008)

Study on train years 1981–2010 only (`scripts/alignment_study.py`). IMD was block-averaged to the 1.5° grid (boxes ≥ 50% on IMD land, 141 cells), and correlated with ERA5 24 h sums for six candidate windows:

| ERA5 24 h window ends | r (all-India daily series) | mean per-cell r |
|---|---|---|
| 00 UTC d−1 | 0.789 | 0.315 |
| 06 UTC d−1 | 0.827 | 0.363 |
| 00 UTC d | 0.930 | 0.568 |
| **06 UTC d** | **0.936** | **0.591** |
| 00 UTC d+1 | 0.862 | 0.499 |
| 06 UTC d+1 | 0.811 | 0.419 |

**Chosen:** IMD day d ↔ ERA5 steps 12 UTC d−1, 18 UTC d−1, 00 UTC d, 06 UTC d (accumulation 06 UTC d−1 → 06 UTC d). Plot: `results/figures/alignment_study.png`.

## 5. Quality checks

| Check | Result |
|---|---|
| Valid IMD land cells | **4,964** (of 129 × 135 native; 18,496 in the padded 136² box) |
| Land mask identical across years | **Yes**, all 5,124 days (1981–2022 JJAS) |
| IMD missing-day fraction per year | **0.0** on land in every year |
| ERA5 NaNs in crop | **0** in all 8 stored variables over 21,000 steps. (`mean_vertically_integrated_moisture_divergence` and `2m_dewpoint_temperature` are 100% NaN in the source store, hence D005.) |
| Dry-day share (< 0.1 mm) | **44.0%** of land cell-days |
| p99 / p99.9 / max (mm/day) | **76.2 / 165.5 / 979** |
| Share ≥ 64.5 mm (heavy) / ≥ 115.6 mm (very heavy) | **1.49% / 0.33%** of land cell-days |
| JJAS mean map: Western Ghats, NE, Himalayan foothill maxima visible | **Yes** (`results/figures/jjas_mean_imd_vs_era5.png`). IMD shows sharp Western Ghats (> 30 mm/day), Meghalaya and foothill maxima |
| ERA5 − IMD JJAS mean bias (land average) | **+0.32 mm/day**, but spatially structured: ERA5 is **> 10 mm/day too dry along the Western Ghats** and Meghalaya, too wet over Arunachal/NE hills, with patchy errors along the Himalayan foothills. The bias is orographic and sub-grid: exactly what a 0.25° downscaler with orography must learn |

Largest values are all around Cherrapunji–Mawsynram (25.25°N, 90.75–91.5°E), including 979 mm on 2022-06-17, which matches the observed ~1,000 mm Mawsynram record that day. **Kept: real, not an artefact.**

## 6. Known issues and limitations

- IMD gauge density varies over time and space (sparser in the Himalaya and NE); the gridded product inherits interpolation smoothing there.
- ERA5 rainfall is a model product with known monsoon biases; the downscaler learns to correct them, so it is tied to ERA5's bias structure.
- ERA5's largest errors are on steep, narrow orography (Western Ghats, Khasi Hills); the input at 1.5° cannot resolve them, so static orography fields are essential.
- Kerala 2018-08-16 (test year, EDA only): ERA5 places the event correctly but as one ~1.5° blob; IMD has > 140 mm/day concentrated along the Ghats.
- The heaviest values (up to 979 mm/day) cluster in the Cherrapunji–Mawsynram cells and are real; models should not be allowed to clip them in the loss.
- Dry days are 44% of land cell-days; heavy (≥ 64.5 mm) 1.5%, very heavy (≥ 115.6 mm) 0.33%. Severe class imbalance for the extremes metrics.

## 7. Normalisation

Statistics to be computed on train years (1981–2010) only, land cells only, and stored in `data/norm_stats.json`. Built in Phase 3 together with `vrishti/data.py`.
