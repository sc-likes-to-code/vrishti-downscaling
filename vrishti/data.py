"""Processed-data access: splits, land mask, IMD target, ERA5 aligned to IMD days (D008).

Everything here is I/O and returns numpy arrays on the CPU; callers move tensors to the GPU.
The processed dataset (~0.65 GB uncompressed) fits in RAM, so arrays are loaded whole and cached.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import xarray as xr

from vrishti import DATA
from vrishti.constants import ALIGN_OFFSETS_H, ERA5_VARS, HEAVY_MM, VERY_HEAVY_MM  # noqa: F401 (re-exported)

SPLITS = {"train": (1981, 2010), "val": (2011, 2015), "test": (2016, 2022),
          "fresh": (2023, 2025)}  # second held-out test, optional data (D024)


def split_years(split: str) -> list[int]:
    y0, y1 = SPLITS[split]
    return list(range(y0, y1 + 1))


def _with_fresh(ds: xr.Dataset, name: str) -> xr.Dataset:
    """Append the 2023-2025 store if it has been downloaded."""
    if not (DATA / name).exists():
        return ds
    new = xr.open_zarr(DATA / name)[list(ds.data_vars)].load()
    return xr.concat([ds, new], dim="time", join="exact")


@lru_cache(maxsize=1)
def _imd() -> xr.DataArray:
    return _with_fresh(xr.open_zarr(DATA / "imd_jjas.zarr")[["rain"]].load(), "imd_fresh.zarr")["rain"]


@lru_cache(maxsize=1)
def _era5() -> xr.Dataset:
    return _with_fresh(xr.open_zarr(DATA / "era5_jjas.zarr")[list(ERA5_VARS)].load(), "era5_fresh.zarr")


@lru_cache(maxsize=1)
def land_mask() -> np.ndarray:
    """(136, 136) bool, True on the 4,964 IMD land cells."""
    return np.isfinite(_imd().isel(time=0).values)


def imd(split: str) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Observed rain (T, 136, 136) float32 mm/day, NaN off land, and its dates."""
    da = _imd()
    da = da.sel(time=da.time.dt.year.isin(split_years(split)))
    return da.values.astype(np.float32), pd.DatetimeIndex(da.time.values)


def imd_days(days: pd.DatetimeIndex) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Like imd(), for specific dates."""
    return _imd().sel(time=days).values.astype(np.float32), days


def era5_steps(days: pd.DatetimeIndex) -> np.ndarray:
    """ERA5 inputs aligned to IMD days: (T, 8 vars, 4 steps, 31, 31) float32. Precip in mm per 6 h."""
    ds = _era5()
    times = np.array([d + pd.Timedelta(hours=h) for d in days for h in ALIGN_OFFSETS_H])
    sub = ds.sel(time=times)
    arr = np.stack([sub[v].values for v in ERA5_VARS], axis=1)  # (T*4, V, 31, 31)
    return arr.reshape(len(days), len(ALIGN_OFFSETS_H), len(ERA5_VARS), *arr.shape[-2:]).transpose(0, 2, 1, 3, 4)


def era5_daily_precip(days: pd.DatetimeIndex) -> np.ndarray:
    """ERA5 24 h precipitation (06 UTC d-1 -> 06 UTC d) on the 1.5 deg grid: (T, 31, 31) mm/day."""
    tp = _era5()["total_precipitation_6hr"]
    times = np.array([d + pd.Timedelta(hours=h) for d in days for h in ALIGN_OFFSETS_H])
    v = tp.sel(time=times).values.reshape(len(days), len(ALIGN_OFFSETS_H), *tp.shape[-2:])
    return v.sum(axis=1).astype(np.float32)
