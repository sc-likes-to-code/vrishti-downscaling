"""ERA5 inputs after 2022, from Google's public ARCO-ERA5 store (anonymous), on our 1.5 deg grid (D024).

The WeatherBench 2 store ends in January 2023. ARCO holds hourly 0.25 deg fields, so each one is fetched into memory,
averaged to 1.5 deg by area, and discarded. Seven of the eight inputs then match WeatherBench 2 to rounding error.
Its moisture transport (300-1000 hPa) is not in ARCO: the full-column transport is mapped onto it with one line per
grid cell, fitted on training years only.

Usage: python scripts/get_era5_arco.py --start 2023 --end 2025     # ~120 MB of network per day; resumable by year
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_budget import enforce

from vrishti import DATA, grids
from vrishti.arco import Arco
from vrishti.data import ALIGN_OFFSETS_H, ERA5_VARS

OUT = DATA / "era5_fresh.zarr"
FIT = DATA / "ivt_arco_fit.npz"
FIT_TIMES = 160


def fit_transport(arco: Arco, pool: ThreadPoolExecutor) -> None:
    """One line per cell from ARCO full-column transport to WeatherBench 2 transport, training years only."""
    ref = xr.open_zarr(DATA / "era5_jjas.zarr")["integrated_vapor_transport"]
    ref = ref.sel(time=ref.time.dt.year <= 2010)
    pick = np.sort(np.random.default_rng(0).choice(ref.sizes["time"], FIT_TIMES, replace=False))
    times = pd.DatetimeIndex(ref.time.values[pick])
    x = np.stack(list(pool.map(arco.column_transport, times)))
    y = ref.isel(time=pick).values.astype("f8")
    xm, ym = x.mean(0), y.mean(0)
    slope = ((x - xm) * (y - ym)).sum(0) / ((x - xm) ** 2).sum(0)
    np.savez(FIT, slope=slope, intercept=ym - slope * xm)
    err = slope * x + ym - slope * xm - y
    print(f"moisture-transport fit: error {np.sqrt((err**2).mean()) / y.std():.3f} of sd on {FIT_TIMES} train times",
          flush=True)


def apply_fit(x: np.ndarray) -> np.ndarray:
    f = np.load(FIT)
    return np.clip(f["slope"] * x + f["intercept"], 0, None)


def fetch(arco: Arco, pool: ThreadPoolExecutor, times: pd.DatetimeIndex) -> xr.Dataset:
    steps = list(pool.map(arco.step, times))
    arrays = {v: np.stack([s[v] for s in steps]) for v in ERA5_VARS}
    arrays["integrated_vapor_transport"] = apply_fit(arrays["integrated_vapor_transport"])
    return xr.Dataset({v: (("time", "latitude", "longitude"), a.astype("f4")) for v, a in arrays.items()},
                      coords={"time": times, "latitude": grids.COARSE_LAT, "longitude": grids.COARSE_LON})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    enforce(quiet=True)
    done_path = OUT.with_suffix(".years.json")
    done = set(json.loads(done_path.read_text())) if done_path.exists() else set()
    arco = Arco()
    with ThreadPoolExecutor(args.workers) as pool:
        if not FIT.exists():
            fit_transport(arco, pool)
        for year in range(args.start, args.end + 1):
            if year in done:
                print(f"{year}: already done, skipping")
                continue
            if arco.final_until < pd.Timestamp(year, 9, 30):
                raise RuntimeError(f"{year}: ERA5 is still preliminary after {arco.final_until.date()}")
            t0 = time.time()
            days = pd.date_range(f"{year}-06-01", f"{year}-09-30")
            times = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days for h in ALIGN_OFFSETS_H])
            sub = fetch(arco, pool, times).chunk({"time": -1, "latitude": -1, "longitude": -1})
            if OUT.exists():
                sub.to_zarr(OUT, mode="a", append_dim="time")
            else:
                sub.to_zarr(OUT, mode="w")
            done.add(year)
            done_path.write_text(json.dumps(sorted(done)))
            print(f"{year}: {len(times)} steps, {time.time() - t0:.0f}s", flush=True)
            enforce(quiet=True)
    print("ERA5 download complete", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # zarr's exit handler hangs on Windows (D022)
