"""Time-alignment study (plan §3.4.1): which ERA5 24 h window best matches IMD day d?

Candidates: ERA5 24 h sums ending at 00 UTC or 06 UTC on day d-1, d, d+1.
ERA5 `total_precipitation_6hr` at timestamp t is the accumulation over (t-6h, t].
IMD is aggregated to the 1.5 deg coarse grid by block-mean over valid 0.25 deg cells.

Scores (train years only, so the choice never peeks at val/test):
  - all-India daily series correlation (land-mean rain)
  - mean per-cell temporal correlation over coarse land cells
Writes results/alignment_study.csv and results/figures/alignment_study.png.

Usage: python scripts/alignment_study.py [--years 1981 2010]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vrishti import DATA, ROOT, grids


def imd_to_coarse(rain: np.ndarray) -> np.ndarray:
    """(T, 136, 136) 0.25 deg -> (T, 31, 31) 1.5 deg by mean of valid fine cells within ±0.75 deg of each centre."""
    T = rain.shape[0]
    out = np.full((T, *grids.COARSE_SHAPE), np.nan, dtype=np.float32)
    for i, la in enumerate(grids.COARSE_LAT):
        rows = np.where(np.abs(grids.TARGET_LAT - la) < 0.75 - 1e-6)[0]
        if rows.size == 0:
            continue
        for j, lo in enumerate(grids.COARSE_LON):
            cols = np.where(np.abs(grids.TARGET_LON - lo) < 0.75 - 1e-6)[0]
            if cols.size == 0:
                continue
            block = rain[:, rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1].reshape(T, -1)
            frac = np.isfinite(block[0]).mean()
            if frac >= 0.5:  # need at least half the block on IMD land
                out[:, i, j] = np.nanmean(block, axis=1)
    return out


def era5_24h(tp6: xr.DataArray, end_hour: int, day_offset: int, days: pd.DatetimeIndex) -> np.ndarray:
    """24 h sum ending at `end_hour` UTC on (day + day_offset) for each IMD day."""
    c = tp6.rolling(time=4).sum()  # value at t = sum over (t-24h, t]
    ends = days + pd.Timedelta(days=day_offset) + pd.Timedelta(hours=end_hour)
    return c.sel(time=ends).values


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs=2, type=int, default=[1981, 2010])
    args = ap.parse_args()
    y0, y1 = args.years

    tp6 = xr.open_zarr(DATA / "era5_jjas.zarr")["total_precipitation_6hr"]
    imd = xr.open_zarr(DATA / "imd_jjas.zarr")["rain"]
    have = set(np.unique(tp6.time.dt.year.values)) & set(np.unique(imd.time.dt.year.values))
    yrs = sorted(y for y in have if y0 <= y <= y1)
    if not yrs:
        raise SystemExit("no overlapping train years downloaded yet")
    y0, y1 = yrs[0], yrs[-1]
    print(f"using {len(yrs)} years: {yrs[0]}-{yrs[-1]}")
    imd = imd.sel(time=imd.time.dt.year.isin(yrs))
    tp6 = tp6.sel(time=tp6.time.dt.year.isin(yrs)).load()
    days = pd.DatetimeIndex(imd.time.values)
    obs = imd_to_coarse(imd.values.astype(np.float32))
    land = np.isfinite(obs[0])


    rows = []
    for off in (-1, 0, 1):
        for hh in (0, 6):
            mod = era5_24h(tp6, hh, off, days)
            o_series = np.nanmean(obs[:, land], axis=1)
            m_series = mod[:, land].mean(axis=1)
            r_india = np.corrcoef(o_series, m_series)[0, 1]
            oc = obs[:, land] - obs[:, land].mean(0)
            mc = mod[:, land] - mod[:, land].mean(0)
            r_cell = np.nanmean((oc * mc).sum(0) / np.sqrt((oc**2).sum(0) * (mc**2).sum(0)))
            label = f"ends {hh:02d}UTC d{off:+d}"
            rows.append({"window": label, "day_offset": off, "end_hour": hh, "r_all_india": r_india, "r_cell_mean": r_cell})
            print(f"{label:<18} r_all_india={r_india:.3f}  r_cell_mean={r_cell:.3f}")

    df = pd.DataFrame(rows).sort_values("r_cell_mean", ascending=False)
    (ROOT / "results/figures").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "results/alignment_study.csv", index=False)
    best = df.iloc[0]
    print(f"\nBEST: {best.window}  (r_cell_mean={best.r_cell_mean:.3f}, r_all_india={best.r_all_india:.3f})")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = df.sort_values(["day_offset", "end_hour"])
    fig, ax = plt.subplots(figsize=(7, 3.5))
    x = np.arange(len(d))
    ax.bar(x - 0.2, d.r_cell_mean, 0.4, label="mean per-cell r")
    ax.bar(x + 0.2, d.r_all_india, 0.4, label="all-India series r")
    ax.set_xticks(x, d.window, rotation=30, ha="right")
    ax.set_ylabel("correlation with IMD day d")
    ax.set_title(f"IMD vs ERA5 24 h window, JJAS {y0}-{y1}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "results/figures/alignment_study.png", dpi=150)


if __name__ == "__main__":
    main()
