"""Coarse context encoder (plan §5.2): 31x31 ERA5 (with ocean context) -> features on the 136x136 target grid.

Convolutions run on the coarse grid so the receptive field covers the Arabian Sea and Bay of Bengal; the
feature map is then sampled bilinearly at the exact target-grid coordinates (equivalent to a learned
upsample followed by a crop to the target box) and refined with a convolution.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from vrishti import grids
from vrishti.models.layers import ResBlock, norm


def target_sampling_grid() -> torch.Tensor:
    """(1, 136, 136, 2) normalised (x=lon, y=lat) coordinates of the target grid inside the coarse box."""
    lon = torch.tensor(grids.TARGET_LON, dtype=torch.float32)
    lat = torch.tensor(grids.TARGET_LAT, dtype=torch.float32)
    gx = (lon - grids.COARSE_LON[0]) / (grids.COARSE_LON[-1] - grids.COARSE_LON[0]) * 2 - 1
    gy = (lat - grids.COARSE_LAT[0]) / (grids.COARSE_LAT[-1] - grids.COARSE_LAT[0]) * 2 - 1
    gyy, gxx = torch.meshgrid(gy, gx, indexing="ij")
    return torch.stack([gxx, gyy], dim=-1)[None]


class ContextEncoder(nn.Module):
    def __init__(self, cin: int = 32, width: int = 128, cout: int = 64, n_blocks: int = 3, dropout: float = 0.0):
        super().__init__()
        self.inp = nn.Conv2d(cin, width, 3, padding=1)
        self.blocks = nn.ModuleList([ResBlock(width, width, dropout=dropout) for _ in range(n_blocks)])
        self.post = nn.Sequential(norm(width), nn.SiLU(), nn.Conv2d(width, cout, 3, padding=1))
        self.register_buffer("grid", target_sampling_grid(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        for b in self.blocks:
            h = b(h)
        h = F.grid_sample(h, self.grid.expand(h.shape[0], -1, -1, -1).to(h.dtype), mode="bilinear",
                          align_corners=True)
        return self.post(h)
