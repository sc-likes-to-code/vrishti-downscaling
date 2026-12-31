"""ERA5 from Google's public ARCO-ERA5 store (anonymous), averaged to our 1.5 deg grid.

Used by scripts/get_era5_arco.py and the release package; needs no local data.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import xarray as xr

from vrishti import grids
from vrishti.constants import ERA5_VARS

URL = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
EAST, NORTH = ("vertical_integral_of_eastward_water_vapour_flux", "vertical_integral_of_northward_water_vapour_flux")
DIRECT = [v for v in ERA5_VARS if v not in ("total_precipitation_6hr", "integrated_vapor_transport")]
LON = slice(50, 112)


def overlap_weights(src: np.ndarray, dst: np.ndarray, dsrc: float, ddst: float, f) -> np.ndarray:
    """(len(dst), len(src)) row-normalised overlap of cells centred on src/dst, measured in the coordinate f."""
    lo = np.maximum(f(src - dsrc / 2)[None], f(dst - ddst / 2)[:, None])
    hi = np.minimum(f(src + dsrc / 2)[None], f(dst + ddst / 2)[:, None])
    w = np.clip(hi - lo, 0, None)
    return w / w.sum(1, keepdims=True)


W_LAT = overlap_weights(np.arange(-90, 90.1, 0.25), np.asarray(grids.COARSE_LAT, float), 0.25, 1.5,
                        lambda x: np.sin(np.deg2rad(np.clip(x, -90, 90))))
W_LON = overlap_weights(np.arange(50, 112.1, 0.25), np.asarray(grids.COARSE_LON, float), 0.25, 1.5, lambda x: x)


class Arco:
    def __init__(self) -> None:
        self.ds = xr.open_zarr(URL, storage_options={"token": "anon"}, chunks=None)
        self.final_until = pd.Timestamp(self.ds.attrs["valid_time_stop"])  # later data is preliminary (ERA5T)

    def field(self, var: str, t: pd.Timestamp) -> np.ndarray:
        for attempt in range(6):
            try:
                a = self.ds[var].sel(time=t).sortby("latitude").sel(longitude=LON).load().values.astype("f8")
                if np.isfinite(a).all():
                    return a
                raise ValueError("missing values")
            except Exception as e:
                if attempt == 5:
                    raise RuntimeError(f"{var} {t}: {e!r}") from e
                time.sleep(5 * (attempt + 1))
        raise AssertionError

    def coarse(self, var: str, t: pd.Timestamp) -> np.ndarray:
        return W_LAT @ self.field(var, t) @ W_LON.T

    def column_transport(self, t: pd.Timestamp) -> np.ndarray:
        return W_LAT @ np.hypot(self.field(EAST, t), self.field(NORTH, t)) @ W_LON.T

    def step(self, t: pd.Timestamp) -> dict[str, np.ndarray]:
        out = {v: self.coarse(v, t) for v in DIRECT}
        rain_m = sum(self.field("total_precipitation", t - pd.Timedelta(hours=h)) for h in range(6))
        out["total_precipitation_6hr"] = 1000.0 * (W_LAT @ rain_m @ W_LON.T)
        out["integrated_vapor_transport"] = self.column_transport(t)  # mapped by apply_fit
        return out
