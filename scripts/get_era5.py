"""Stream ERA5 (WeatherBench 2, 1.5 deg, 6-hourly) for JJAS, crop to the coarse box, append to data/era5_jjas.zarr.

Nothing raw is written to disk: every global chunk is fetched into memory, cropped, and discarded.
Resumable: finished years are listed in data/era5_jjas.years.json and skipped on rerun.

Usage: python scripts/get_era5.py --start 1981 --end 2022 [--vars v1 v2 ...]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_budget import enforce

from vrishti import DATA, grids

URL = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
VARS = [
    "total_precipitation_6hr",
    "total_column_water_vapour",
    "integrated_vapor_transport",
    "total_column_water",  # replaces MVIMD, which is all-NaN in this store (D005)
    "mean_sea_level_pressure",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_temperature",
]
OUT = DATA / "era5_jjas.zarr"
DONE = DATA / "era5_jjas.years.json"


def open_store() -> xr.Dataset:
    ds = xr.open_zarr(URL, storage_options={"token": "anon"}, chunks={})
    ds = ds.sortby("latitude")  # WB2 stores north->south; we use ascending (D003)
    return ds


def crop(ds: xr.Dataset) -> xr.Dataset:
    return ds.sel(latitude=grids.COARSE_LAT, longitude=grids.COARSE_LON, method="nearest", tolerance=1e-3)


def fetch_year(ds: xr.Dataset, year: int, variables: list[str]) -> xr.Dataset:
    # halo for the time-alignment study (§3.4): a 24 h window ending 00 UTC on May 31 (day d-1 for
    # June 1) needs steps from May 30 06 UTC; the latest candidate ends Oct 1 06 UTC.
    t = slice(f"{year}-05-30T00", f"{year}-10-01T18")
    sub = crop(ds[variables].sel(time=t)).load()
    if "total_precipitation_6hr" in sub:
        sub["total_precipitation_6hr"] = sub["total_precipitation_6hr"] * 1000.0  # m -> mm
        sub["total_precipitation_6hr"].attrs["units"] = "mm"
    # WB2 stores (time, longitude, latitude); we store (time, latitude, longitude) everywhere (D003)
    sub = sub.transpose("time", "latitude", "longitude").astype("float32")
    # exact coordinates from grids.py so downstream code never sees float noise
    sub = sub.assign_coords(latitude=grids.COARSE_LAT, longitude=grids.COARSE_LON)
    for v in sub.variables:  # drop the source store's zarr-v2 codecs; let the writer pick its defaults
        sub[v].encoding = {}
    return sub


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=1981)
    ap.add_argument("--end", type=int, default=2022)
    ap.add_argument("--vars", nargs="+", default=VARS)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    enforce(quiet=True)
    DATA.mkdir(exist_ok=True)
    done_path = args.out.with_suffix(".years.json")
    done = set(json.loads(done_path.read_text())) if done_path.exists() else set()

    ds = open_store()
    for year in range(args.start, args.end + 1):
        if year in done:
            print(f"{year}: already done, skipping")
            continue
        t0 = time.time()
        for attempt in range(5):
            try:
                sub = fetch_year(ds, year, args.vars)
                break
            except Exception as e:  # noqa: BLE001 — network hiccups; retry anything
                print(f"{year}: attempt {attempt} failed: {e!r}")
                time.sleep(20 * (attempt + 1))
        else:
            raise RuntimeError(f"{year}: giving up after 5 attempts")

        n_nan = int(sum(np.isnan(sub[v].values).sum() for v in sub.data_vars))
        bad = [v for v in sub.data_vars if np.isnan(sub[v].values).mean() > 0.01]
        if bad:
            raise RuntimeError(f"{year}: variables with >1% NaN in the crop: {bad}")
        sub = sub.chunk({"time": -1, "latitude": -1, "longitude": -1})
        if args.out.exists():
            sub.to_zarr(args.out, mode="a", append_dim="time")
        else:
            sub.to_zarr(args.out, mode="w")
        done.add(year)
        done_path.write_text(json.dumps(sorted(done)))
        print(f"{year}: {sub.sizes['time']} steps, NaNs={n_nan}, {time.time() - t0:.0f}s", flush=True)
        enforce(quiet=True)


if __name__ == "__main__":
    main()
    # On Windows, zarr's atexit cleanup hangs closing the event loop gcsfs used (D022). Every write
    # above is synchronous, so leave without running the exit handlers.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
