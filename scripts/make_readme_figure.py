"""README main figure: one flood day as ERA5 input, Vrishti output and the observation (about 20 s, GPU).

  python scripts/make_readme_figure.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import PROB_CMAP, PROB_EDGES, heavy_probability, predict
from vrishti import ROOT, data
from vrishti.eval.forecasts import FINAL
from vrishti.grids import COARSE_LAT, COARSE_LON
from vrishti.plotting import RAIN_CMAP, RAIN_EDGES, RAIN_NORM, show_map

DAY = "2023-07-09"


def main() -> None:
    days = pd.DatetimeIndex([DAY])
    obs, era5 = data.imd_days(days)[0][0], data.era5_daily_precip(days)[0]
    _, ens = predict(FINAL, DAY, 12, 0)
    fig, ax = plt.subplots(1, 4, figsize=(13.2, 4.5), layout="constrained")
    im = show_map(ax[0], np.full_like(obs, np.nan))
    ax[0].pcolormesh(COARSE_LON, COARSE_LAT, era5, cmap=RAIN_CMAP, norm=RAIN_NORM, shading="nearest", zorder=1.1)
    show_map(ax[1], ens[0])
    pm = show_map(ax[2], heavy_probability(ens))
    pm.set_norm(BoundaryNorm(PROB_EDGES, PROB_CMAP.N))
    pm.set_cmap(PROB_CMAP)
    show_map(ax[3], obs)
    titles = [("Input", "ERA5 rainfall, 1.5°"), ("Vrishti", "1 of 16 possible maps, 0.25°"),
              ("Vrishti", "chance of heavy rain"), ("What fell", "IMD rain gauges, 0.25°")]
    for a, (big, small) in zip(ax, titles):
        a.text(0, 1.085, big, transform=a.transAxes, fontsize=14, fontweight="semibold", va="bottom")
        a.text(0, 1.02, small, transform=a.transAxes, fontsize=10.5, color="#555555", va="bottom")
    kw = {"orientation": "horizontal", "fraction": 0.05, "pad": 0.02}
    cb = fig.colorbar(im, ax=[ax[0], ax[1]], aspect=40, extend="max", ticks=RAIN_EDGES, **kw)
    cb.ax.set_xticklabels([f"{e:g}" for e in RAIN_EDGES])
    cb.set_label("Rainfall, mm/day (heavy from 64.5)")
    cp = fig.colorbar(pm, ax=ax[2:3], aspect=19, ticks=PROB_EDGES, **kw)
    cp.set_label("% of the 16 maps with at least 64.5 mm")
    cb2 = fig.colorbar(im, ax=ax[3:4], aspect=19, extend="max", ticks=RAIN_EDGES[::2], **kw)
    cb2.ax.set_xticklabels([f"{e:g}" for e in RAIN_EDGES[::2]])
    cb2.set_label("Rainfall, mm/day")
    for c in (cb, cp, cb2):
        c.outline.set_visible(False)
    out = ROOT / "results/figures/readme_main.png"
    fig.savefig(out, dpi=140, bbox_inches="tight", pad_inches=0.12)
    print(out)


if __name__ == "__main__":
    main()
