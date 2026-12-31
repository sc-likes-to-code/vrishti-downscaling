"""Data-quality checks (plan §3.4.2-5). Prints a report for the data card and writes sanity-map figures.

  2. land mask: valid IMD cells, identical across all days/years
  3. missing values: IMD NaN-on-land fraction per year; ERA5 NaN check
  4. distribution: dry-day share (< 0.1 mm), p99, p99.9, max (land cells, all days)
  5. sanity maps: JJAS mean IMD next to ERA5 (bilinear to 0.25 deg) and their difference

Usage: python scripts/data_quality.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vrishti import DATA, ROOT, grids


def main() -> None:
    report: dict = {}
    imd = xr.open_zarr(DATA / "imd_jjas.zarr")["rain"]
    rain = imd.values.astype(np.float32)  # (T, 136, 136), ~36 MB per 1000 days in float32
    years = imd.time.dt.year.values

    # 2. land mask
    valid = np.isfinite(rain)
    mask = valid.any(axis=0)
    always = valid.all(axis=0)
    report["valid_land_cells"] = int(mask.sum())
    report["cells_valid_on_every_day"] = int(always.sum())
    report["mask_identical_all_days"] = bool((mask == always).all())

    # 3. missing values on land, per year
    miss = {}
    for y in np.unique(years):
        sel = years == y
        miss[int(y)] = float(1.0 - valid[sel][:, mask].mean())
    report["imd_missing_frac_on_land_max_year"] = max(miss.values())
    report["imd_missing_frac_by_year"] = miss
    report["days"] = int(rain.shape[0])
    report["years"] = [int(years.min()), int(years.max())]

    era5_path = DATA / "era5_jjas.zarr"
    era5 = xr.open_zarr(era5_path) if era5_path.exists() else None
    if era5 is not None:
        report["era5_nan_counts"] = {v: int(np.isnan(era5[v].values).sum()) for v in era5.data_vars}
        report["era5_steps"] = int(era5.sizes["time"])

    # 4. distribution (land cells)
    land_vals = rain[:, mask]
    report["dry_day_share_lt_0p1mm"] = float(np.nanmean(land_vals < 0.1))
    report["p99_mm"] = float(np.nanpercentile(land_vals, 99))
    report["p99p9_mm"] = float(np.nanpercentile(land_vals, 99.9))
    report["max_mm"] = float(np.nanmax(land_vals))
    report["frac_ge_64p5mm"] = float(np.nanmean(land_vals >= 64.5))
    report["frac_ge_115p6mm"] = float(np.nanmean(land_vals >= 115.6))

    np.save(DATA / "land_mask.npy", mask)
    out = ROOT / "results" / "data_quality.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    for k, v in report.items():
        if k != "imd_missing_frac_by_year":
            print(f"{k:<34} {v}")

    # 5. sanity maps
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    imd_mean = np.nanmean(rain, axis=0)
    ext = [grids.TARGET_LON[0], grids.TARGET_LON[-1], grids.TARGET_LAT[0], grids.TARGET_LAT[-1]]
    panels = [("IMD JJAS mean (mm/day)", imd_mean, "YlGnBu", (0, 30))]
    if era5 is not None:
        tp = era5["total_precipitation_6hr"]
        tp = tp.sel(time=tp.time.dt.month.isin([6, 7, 8, 9]) & tp.time.dt.year.isin(np.unique(years)))
        e_mean = (tp.mean("time") * 4).interp(latitude=grids.TARGET_LAT, longitude=grids.TARGET_LON).values
        e_mean = np.where(mask, e_mean, np.nan)
        panels += [("ERA5 JJAS mean, bilinear (mm/day)", e_mean, "YlGnBu", (0, 30)),
                   ("ERA5 − IMD (mm/day)", e_mean - imd_mean, "RdBu", (-10, 10))]
        report["era5_minus_imd_land_mean_mm"] = float(np.nanmean(e_mean - imd_mean))
        print(f"{'era5_minus_imd_land_mean_mm':<34} {report['era5_minus_imd_land_mean_mm']:.2f}")
        out.write_text(json.dumps(report, indent=2))

    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.6))
    for ax, (title, arr, cmap, (lo, hi)) in zip(np.atleast_1d(axes), panels):
        im = ax.imshow(arr, origin="lower", extent=ext, cmap=cmap, vmin=lo, vmax=hi)
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(f"JJAS {report['years'][0]}–{report['years'][1]}")
    fig.tight_layout()
    (ROOT / "results/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "results/figures/jjas_mean_imd_vs_era5.png", dpi=130)
    print("wrote results/data_quality.json and results/figures/jjas_mean_imd_vs_era5.png")


if __name__ == "__main__":
    main()
