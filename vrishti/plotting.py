"""Map style shared by scripts/make_figures.py and app.py."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from vrishti import data
from vrishti.grids import TARGET_LAT, TARGET_LON

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RAIN_EDGES = [0, 2.5, 7.5, 15.6, 35.5, 64.5, 115.6, 204.5]  # IMD daily-rain categories
RAIN_CMAP = ListedColormap(["#f3f3f0", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be", "#0f4a96"],
                           over="#06152e", bad="white")
RAIN_NORM = BoundaryNorm(RAIN_EDGES, RAIN_CMAP.N)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 10, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "lines.linewidth": 2, "legend.frameon": False, "figure.facecolor": "white", "savefig.dpi": 200,
})


def show_map(ax, arr, box=None, pad=2.5):
    im = ax.pcolormesh(TARGET_LON, TARGET_LAT, np.ma.masked_invalid(arr), cmap=RAIN_CMAP, norm=RAIN_NORM,
                       shading="nearest", rasterized=True)
    ax.contour(TARGET_LON, TARGET_LAT, data.land_mask().astype(float), [0.5], colors="#555555", linewidths=0.5)
    ax.set_aspect(1 / np.cos(np.deg2rad(22)))
    ax.set(xticks=[], yticks=[])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set(xlim=(67, 98.5), ylim=(6.3, 38.2))
    if box:
        a, b, c, d = box
        ax.set(xlim=(c - pad, d + pad), ylim=(a - pad, b + pad))
        ax.plot([c, d, d, c, c], [a, a, b, b, a], color=INK, lw=0.9)
    return im


def rain_bar(fig, im, axes):
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.045, pad=0.03, aspect=45, extend="max",
                      ticks=RAIN_EDGES)
    cb.ax.set_xticklabels([f"{e:g}" for e in RAIN_EDGES])
    cb.set_label("Rainfall (mm/day), IMD intensity categories; 64.5 = heavy, 115.6 = very heavy")
    cb.outline.set_visible(False)
