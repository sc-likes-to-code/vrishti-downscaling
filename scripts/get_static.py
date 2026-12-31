"""Read the ERA5 0.25 deg invariants once, crop to the 136x136 target box, save data/static.npz (< 1 MB).

Usage: python scripts/get_static.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vrishti import DATA, grids

URL = "gs://weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr"
FIELDS = ["geopotential_at_surface", "standard_deviation_of_orography", "land_sea_mask"]
G = 9.80665


def main() -> None:
    ds = xr.open_zarr(URL, storage_options={"token": "anon"}, chunks=None)
    ds = ds.sortby("latitude")
    out = {}
    for name in FIELDS:
        da = ds[name]
        if "time" in da.dims:  # invariants sometimes carry a time axis
            da = da.isel(time=0)
        da = da.sel(latitude=grids.TARGET_LAT, longitude=grids.TARGET_LON, method="nearest", tolerance=1e-3)
        arr = da.transpose("latitude", "longitude").values.astype(np.float32)  # WB2 stores (lon, lat)
        assert arr.shape == grids.TARGET_SHAPE, (name, arr.shape)
        assert np.isfinite(arr).all(), f"{name} has non-finite values"
        out[name] = arr
    out["orography_m"] = out.pop("geopotential_at_surface") / G
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(DATA / "static.npz", lat=grids.TARGET_LAT, lon=grids.TARGET_LON, **out)
    for k, v in out.items():
        print(f"{k:<34} min={v.min():9.2f} max={v.max():9.2f} mean={v.mean():9.2f}")
    print("saved", DATA / "static.npz", f"{(DATA / 'static.npz').stat().st_size / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
