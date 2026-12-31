"""Download IMD 0.25 deg daily rainfall one year at a time, keep JJAS, pad to 136x136, append to data/imd_jjas.zarr.

The raw .grd file (~25 MB) lives in a temp dir that is deleted after each year.
Resumable: finished years are listed in data/imd_jjas.years.json.

Usage: python scripts/get_imd.py --start 1981 --end 2022
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import imdlib as imd
import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_budget import enforce

from vrishti import DATA, grids

OUT = DATA / "imd_jjas.zarr"
TMP = DATA / "_tmp_imd"


def to_lat_lon(da: xr.DataArray) -> xr.DataArray:
    """Normalise imdlib's output to dims (time, lat, lon), ascending, NaN for missing."""
    rename = {d: n for d, n in [("latitude", "lat"), ("longitude", "lon")] if d in da.dims}
    da = da.rename(rename).transpose("time", "lat", "lon").sortby("lat").sortby("lon")
    da = da.where(da > -998.0)  # -999 -> NaN
    return da


def fetch_year(year: int) -> xr.DataArray:
    for attempt in range(5):
        try:
            TMP.mkdir(parents=True, exist_ok=True)
            imd.get_data("rain", year, year, fn_format="yearwise", file_dir=str(TMP))
            data = imd.open_data("rain", year, year, "yearwise", str(TMP))
            da = data.get_xarray()
            if isinstance(da, xr.Dataset):
                da = da[next(iter(da.data_vars))]
            return to_lat_lon(da).load()
        except Exception as e:  # noqa: BLE001 — IMD server is flaky; retry anything
            print(f"{year}: attempt {attempt} failed: {e!r}", flush=True)
            shutil.rmtree(TMP, ignore_errors=True)
            time.sleep(30 * (attempt + 1))
    raise RuntimeError(f"{year}: giving up after 5 attempts")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=1981)
    ap.add_argument("--end", type=int, default=2022)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    out_path = args.out

    enforce(quiet=True)
    DATA.mkdir(exist_ok=True)
    done_path = out_path.with_suffix(".years.json")
    done = set(json.loads(done_path.read_text())) if done_path.exists() else set()

    for year in range(args.start, args.end + 1):
        if year in done:
            print(f"{year}: already done, skipping")
            continue
        t0 = time.time()
        da = fetch_year(year)
        try:
            if not (np.allclose(da.lat.values, grids.IMD_LAT) and np.allclose(da.lon.values, grids.IMD_LON)):
                raise ValueError(f"{year}: unexpected IMD grid {da.lat.values[[0, -1]]} {da.lon.values[[0, -1]]}")
            jjas = da.sel(time=da.time.dt.month.isin([6, 7, 8, 9]))
            arr = grids.pad_imd_to_target(jjas.values.astype(np.float32)).astype(np.float16)
            out = xr.Dataset(
                {"rain": (("time", "lat", "lon"), arr, {"units": "mm/day", "source": "IMD 0.25deg gridded"})},
                coords={"time": jjas.time.values, "lat": grids.TARGET_LAT, "lon": grids.TARGET_LON},
            ).chunk({"time": -1, "lat": -1, "lon": -1})  # one chunk per year (122 days) keeps appends aligned
            if out_path.exists():
                out.to_zarr(out_path, mode="a", append_dim="time")
            else:
                out.to_zarr(out_path, mode="w")
        finally:
            shutil.rmtree(TMP, ignore_errors=True)
        done.add(year)
        done_path.write_text(json.dumps(sorted(done)))
        valid = np.isfinite(arr[0]).sum()
        print(f"{year}: {arr.shape[0]} days, valid cells day0={valid}, "
              f"max={np.nanmax(arr):.0f} mm, {time.time() - t0:.0f}s", flush=True)
        enforce(quiet=True)


if __name__ == "__main__":
    main()
