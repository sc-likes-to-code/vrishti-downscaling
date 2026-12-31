# Fresh test, 2023–2025: rules

**Fixed on 2026-12-10, before any 2023–2025 forecast was made or scored.** Why this is possible: D023.

## Data
- JJAS 2023–2025: 366 days, the same 4,964 land cells, IMD observations as published. Checked so far: dates, missing values, coverage and yearly maximum only.
- ERA5 from ARCO-ERA5 (`scripts/get_era5_arco.py`). Moisture transport is approximate (RELEASE_CHECKS.md §4). It is not corrected after seeing scores.
- Every day and land cell is scored; a day is dropped for all models only if its data is missing.

## Candidates
- **Main:** `diffusion` (log1p), the 2016–2022 headline model.
- **Fourth-root:** `diffusion_pow025`, best on validation (D020).

Primary setting: 18 Heun steps, 16 members, seed 0, as on validation. Baselines: climatology, bilinear, BCSD and both U-Nets.

## Targets (unchanged from SUCCESS_TARGETS.md)
1. CRPS below both U-Nets and BCSD
2. Spread–skill 0.8–1.2 and rank flatness ≤ 0.25
3. BSS at 64.5 mm vs the climatological ensemble > 0 and above both U-Nets
4. |PSD log-ratio| below 200 km ≤ 0.15 and closer to 0 than both U-Nets

## Which model to recommend
**Fourth-root** if both hold; otherwise **Main**:
- its CRPS is lower, with the 95% interval of the paired daily difference entirely below 0 (bootstrap of 10-day blocks within each year, 10,000 draws);
- it passes at least as many targets as Main.

## Is it good enough to release?
**Yes** if the recommended model passes targets 1 and 3 and at least three of the four. The user makes the final decision.

## 12 or 18 sampling steps?
Both models are also scored at 12 steps. Recommend 12 for the chosen model only if it passes at least as many targets as 18 and its CRPS is at most 0.5% higher. The 18-step scores stay the reported result.

## Reporting
All scores are published, good or bad. The 2016–2022 results stay as they are. Nothing is retrained or tuned on these years; once used, 2023–2025 is no longer unseen.

## Results (2026-12-10)

The rules above are unchanged. Verdict from `scripts/fresh_test.py` ([json](../results/fresh_test.json), [all scores](../results/metrics_fresh.csv)): **fourth-root model, good enough to release, 12 sampling steps.** The user approved it the same day (D026).

| | U-Net | U-Net, fourth-root | Main, 18 | **Fourth-root, 18** | Main, 12 | Fourth-root, 12 |
|---|---|---|---|---|---|---|
| CRPS, mm/day | 5.178 | 5.117 | 3.890 | **3.823** | 3.874 | 3.812 |
| Spread–skill | – | – | 0.759 | **0.828** | 0.808 | 0.877 |
| Rank flatness | – | – | 0.123 | **0.096** | 0.107 | 0.084 |
| BSS, 64.5 mm | 0.076 | 0.083 | 0.205 | **0.211** | 0.206 | 0.210 |
| PSD log-ratio | −2.03 | −1.96 | −0.084 | **−0.060** | −0.018 | −0.001 |
| Bias, mm/day | −2.82 | −3.01 | −1.63 | **−1.02** | −1.49 | −0.87 |
| 99th percentile ÷ observed | 0.57 | 0.61 | 0.81 | **0.88** | 0.84 | 0.91 |
| Targets passed | – | – | 3 of 4 (fails 2) | **4 of 4** | 4 of 4 | 4 of 4 |

BCSD: CRPS 6.968. Fourth-root minus main CRPS: −0.067 mm/day, 95% interval −0.080 to −0.058, and lower in all three years.

The main model fails calibration here just as it did on 2016–2022 (0.759 and 0.76).

**Caveats**
- BCSD still has better heavy-rain CSI (0.226 against 0.194) and better heavy-rain placement at 28 km (FSS 0.369 against 0.283).
- The CRPS gain is small (1.7%). The larger gains are in bias, spread and extremes.
- Each model is one training run, so the interval covers day-to-day variation, not retraining.
- Moisture transport is approximate (above).

**Run notes.** Two runs stopped with GPU out-of-memory errors before producing any score, and were restarted with the same settings and seed. The first stopped two minutes after an Android emulator started; the cause of the second is unknown.
