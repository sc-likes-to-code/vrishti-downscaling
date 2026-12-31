"""Single source of truth for every grid in the project (see docs/DECISIONS.md D002, D003).

All arrays are stored with latitude and longitude ascending (row 0 = southernmost).
"""

from __future__ import annotations

import numpy as np

FINE_STEP = 0.25
COARSE_STEP = 1.5


def _axis(start: float, stop: float, step: float) -> np.ndarray:
    n = round((stop - start) / step) + 1
    return np.round(start + step * np.arange(n), 4)


# IMD native 0.25 deg grid (imdlib definition): 129 lat x 135 lon
IMD_LAT = _axis(6.5, 38.5, FINE_STEP)
IMD_LON = _axis(66.5, 100.0, FINE_STEP)

# Target / output grid: IMD padded 7 rows north and 1 column east -> 136 x 136
TARGET_LAT = _axis(6.5, 40.25, FINE_STEP)
TARGET_LON = _axis(66.5, 100.25, FINE_STEP)

# Coarse ERA5 input box with ocean context: 31 x 31 at 1.5 deg
COARSE_LAT = _axis(0.0, 45.0, COARSE_STEP)
COARSE_LON = _axis(58.5, 103.5, COARSE_STEP)

TARGET_SHAPE = (TARGET_LAT.size, TARGET_LON.size)
COARSE_SHAPE = (COARSE_LAT.size, COARSE_LON.size)
IMD_SHAPE = (IMD_LAT.size, IMD_LON.size)

# Where the IMD grid sits inside the target grid
IMD_ROW0 = int(np.searchsorted(TARGET_LAT, IMD_LAT[0]))
IMD_COL0 = int(np.searchsorted(TARGET_LON, IMD_LON[0]))

assert TARGET_SHAPE == (136, 136), TARGET_SHAPE
assert COARSE_SHAPE == (31, 31), COARSE_SHAPE
assert IMD_SHAPE == (129, 135), IMD_SHAPE


def pad_imd_to_target(arr: np.ndarray, fill: float = np.nan) -> np.ndarray:
    """Pad an array whose last two dims are IMD (lat asc, lon asc) to the 136x136 target grid."""
    if arr.shape[-2:] != IMD_SHAPE:
        raise ValueError(f"expected trailing shape {IMD_SHAPE}, got {arr.shape[-2:]}")
    dtype = arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float32
    out = np.full(arr.shape[:-2] + TARGET_SHAPE, fill, dtype=dtype)
    r, c = IMD_ROW0, IMD_COL0
    out[..., r:r + IMD_SHAPE[0], c:c + IMD_SHAPE[1]] = arr
    return out
