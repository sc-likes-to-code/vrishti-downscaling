"""Figures for docs/report.pdf: the 2023-2025 test, from saved results only (no model is run).

  python scripts/make_report_figures.py

Reads results/metrics/fresh_*.json and outputs/fresh_*.npz; writes results/figures/report_*.png.
"""

from __future__ import annotations

from functools import cache

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from make_figures import load, save

from vrishti import ROOT, data
from vrishti.grids import TARGET_LAT, TARGET_LON
from vrishti.plotting import INK, INK2, rain_bar, show_map

FINAL, OLD = "diffusion_pow025", "diffusion"
MODELS = {
    FINAL: ("Vrishti (final)", "#257de0", "-", "o"),
    OLD: ("Old model", "#8a8a8a", (0, (5, 2)), "v"),
    "unet_pow025": ("U-Net", "#f47230", "--", "s"),
    "bcsd": ("BCSD", "#00b894", "-.", "^"),
    "bilinear": ("ERA5 bilinear", "#f2a600", ":", "D"),
}
BLUE, GREY = MODELS[FINAL][1], MODELS[OLD][1]


@cache
def saved(name: str, key: str) -> np.ndarray:
    with np.load(ROOT / "outputs" / f"fresh_{name}.npz") as z:
        return z[key].astype(np.float32)


def field(name: str, i: int, key: str = "members", m: int = 0) -> np.ndarray:
    a = saved(name, key)
    return to_map(a[i, m] if key == "members" else a[i])


def to_map(v: np.ndarray) -> np.ndarray:
    mask = data.land_mask()
    out = np.full(mask.shape, np.nan, np.float32)
    out[mask] = v
    return out


def examples():
    obs, days = data.imd("fresh")
    cols = ["ERA5 input", "Observed (IMD)", "U-Net", "Vrishti, member 1", "Vrishti, member 2"]
    fig, axes = plt.subplots(2, 5, figsize=(12.2, 5.9), layout="constrained")
    for row, (day, name) in zip(axes, [("2023-07-09", "North India floods"), ("2024-07-30", "Wayanad landslides")]):
        i = int(days.get_loc(pd.Timestamp(day)))
        arrs = [field("bilinear", i), obs[i], field("unet_pow025", i), field(FINAL, i), field(FINAL, i, m=1)]
        for ax, a in zip(row, arrs):
            im = show_map(ax, a)
        row[0].text(-0.02, 0.5, f"{name}\n{pd.Timestamp(day):%d %b %Y}", transform=row[0].transAxes, rotation=90,
                    ha="right", va="center", fontsize=10, fontweight="semibold")
    for ax, t in zip(axes[0], cols):
        ax.set_title(t, fontsize=11)
    rain_bar(fig, im, axes)
    save(fig, "report_examples")


def detail():
    """Power spectrum and rain distribution."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.9), layout="constrained")
    p = load("fresh", FINAL)["extras"]["psd"]
    a.loglog(p["wavelength_km"], p["obs"], color=INK, lw=2.4, label="Observed (IMD)", zorder=5)
    for n, (lab, c, ls, _) in MODELS.items():
        q = load("fresh", n)["extras"]["psd"]
        a.loglog(q["wavelength_km"], q["fcst"], color=c, ls=ls, label=lab, lw=1.6)
    a.axvspan(min(p["wavelength_km"]), 200, color=INK, alpha=0.05, lw=0)
    a.text(193, a.get_ylim()[1] * 0.6, "scored range,\nbelow 200 km", color=INK2, fontsize=8, va="top")
    a.invert_xaxis()
    t = [x for x in (1000, 500, 200, 100, 60) if min(p["wavelength_km"]) <= x <= max(p["wavelength_km"])]
    a.set_xticks(t, [str(x) for x in t])
    a.minorticks_off()
    a.set(xlabel="Wavelength (km), finer detail to the right", ylabel="Rainfall power", title="Fine-scale detail")
    a.legend(loc="lower left", fontsize=8)
    lv = load("fresh", FINAL)["extras"]["qq"]["levels"][1:]
    for n, (lab, c, ls, mk) in MODELS.items():
        q = load("fresh", n)["extras"]["qq"]
        b.plot(range(len(lv)), np.array(q["fcst"][1:]) / np.array(q["obs"][1:]), color=c, ls=ls, marker=mk, ms=6,
               mec="white", mew=1, label=lab, lw=1.6)
    b.axhline(1, color=INK, lw=1)
    b.set(xticks=range(len(lv)), xticklabels=[f"{100 * v:g}th" for v in lv], xlabel="Rainfall percentile",
          ylabel="Model ÷ observed", title="Rain amounts", ylim=(0.4, None))
    save(fig, "report_detail")


def calibration():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained", width_ratios=[1, 1, 1])
    top = 0
    for ax, n, c, t in ((axes[0], FINAL, BLUE, "Final model"), (axes[1], OLD, GREY, "Old model")):
        rh = 100 * np.array(load("fresh", n)["extras"]["rank_hist"])
        top = max(top, rh.max())
        ax.bar(range(1, 18), rh, width=0.78, color=c)
        ax.axhline(100 / 17, color=INK, lw=1)
        ax.grid(axis="x", visible=False)
        ax.set(title=f"{t}: rank of the observation", xlabel="Rank (1 = below all 16 members)", xticks=[1, 5, 9, 13, 17])
    for ax in axes[:2]:
        ax.set_ylim(0, top * 1.08)
    axes[0].set_ylabel("Share of cell-days (%)")
    axes[0].text(9, 100 / 17 + 0.15, "line: perfectly calibrated", ha="center", fontsize=8, color=INK2)
    b = axes[2]
    b.plot([0, 1], [0, 1], color=INK, lw=1)
    for n, c, mk in ((OLD, GREY, "v"), (FINAL, BLUE, "o")):
        r = load("fresh", n)["extras"]["reliability_64.5mm"]
        p, o, k = (np.array(r[x], float) for x in ("p_mean", "o_freq", "count"))
        ok = k >= 200
        b.plot(p[ok], o[ok], color=c, marker=mk, ms=6, mec="white", mew=1, label=MODELS[n][0], lw=1.6)
    b.set(title="Heavy-rain probabilities", xlabel="Forecast probability", ylabel="Observed frequency", xlim=(0, 1),
          ylim=(0, 1))
    b.set_aspect("equal")
    b.legend(loc="upper left", fontsize=8)
    save(fig, "report_calibration")


def bias_map():
    obs, _ = data.imd("fresh")
    o = obs[:, data.land_mask()].mean(0)
    f = saved(FINAL, "members").mean((0, 1))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.9), layout="constrained")
    im = show_map(axes[0], to_map(o))
    show_map(axes[1], to_map(f))
    d = show_map(axes[2], to_map(f - o))
    d.set_norm(matplotlib.colors.BoundaryNorm([-8, -4, -2, -1, 1, 2, 4, 8], 256, extend="both"))
    d.set_cmap(matplotlib.colors.LinearSegmentedColormap.from_list("bias", ["#7a2d08", "#e56d33", "#f0f0f0", "#338ced",
                                                                            "#0f4a96"]))
    for ax, t in zip(axes, ("Observed average", "Vrishti average", "Difference (brown = too dry)")):
        ax.set_title(t)
    c1 = fig.colorbar(im, ax=axes[:2], orientation="horizontal", fraction=0.05, pad=0.02, aspect=35, extend="max")
    c1.set_label("Rainfall (mm/day)")
    c2 = fig.colorbar(d, ax=axes[2], orientation="horizontal", fraction=0.05, pad=0.02, aspect=20,
                      ticks=[-8, -4, -2, -1, 1, 2, 4, 8])
    c2.set_label("mm/day")
    for c in (c1, c2):
        c.outline.set_visible(False)
    save(fig, "report_bias")


def fss():
    km = [28, 83, 139, 194]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), sharey=True, layout="constrained")
    for ax, thr, t in zip(axes, ("10", "64.5"), ("Rain of 10 mm/day or more", "Heavy rain, 64.5 mm/day or more")):
        for n, (lab, c, ls, mk) in MODELS.items():
            s = load("fresh", n)["summary"]
            ax.plot(km, [s[f"fss_{thr}mm_{k}km"] for k in km], color=c, ls=ls, marker=mk, ms=6, mec="white", mew=1,
                    label=lab, lw=1.6)
        ax.set(title=t, xlabel="Neighbourhood width (km)", xticks=km, ylim=(0, 1))
    axes[0].set_ylabel("Fractions skill score (1 = perfect)")
    axes[1].legend(loc="upper left", ncols=2, fontsize=8)
    save(fig, "report_fss")


def numbers():
    """Facts quoted in the report that are not in the metric files."""
    obs, days = data.imd("fresh")
    o = obs[:, data.land_mask()]
    for n in (FINAL, OLD):
        rh = np.array(load("fresh", n)["extras"]["rank_hist"])
        lo, hi = saved(n, "p10"), saved(n, "p90")
        wet = o >= 1
        inside = (o >= lo - 1e-3) & (o <= hi + 1e-3)
        print(n, f"above all members {100 * rh[-1]:.1f}%, below all {100 * rh[0]:.1f}%; p10-p90 covers {100 * inside.mean():.1f}% "
              f"of all and {100 * inside[wet].mean():.1f}% of wet cell-days")
        cd = np.array(load("fresh", n)["extras"]["crps_daily"]).reshape(3, 122).mean(1)
        print("  CRPS by year", cd.round(3))
    f = saved(FINAL, "members").mean((0, 1))
    d = f - o.mean(0)
    print(f"cells too dry {100 * (d < 0).mean():.0f}%, by >2 mm/day {100 * (d < -2).mean():.0f}%, bias pattern r "
          f"{np.corrcoef(f, o.mean(0))[0, 1]:.3f}")
    lat, lon = np.meshgrid(TARGET_LAT, TARGET_LON, indexing="ij")
    m = data.land_mask()
    for t, day, (a, b, c, e) in (("North India", "2023-07-09", (29.5, 33.5, 74.5, 79)), ("Kerala/Wayanad", "2024-07-30", (10.5, 13, 74.5, 77))):
        i = int(days.get_loc(pd.Timestamp(day)))
        s = ((lat >= a) & (lat <= b) & (lon >= c) & (lon <= e))[m]
        mem = saved(FINAL, "members")[i, :, s].mean(0)
        print(t, f"cells {s.sum()} IMD {o[i][s].mean():.0f}, members {np.sort(mem).round(0)}, U-Net "
              f"{saved('unet_pow025', 'members')[i, 0][s].mean():.0f}, BCSD {saved('bcsd', 'members')[i, 0][s].mean():.0f}, "
              f"bilinear {saved('bilinear', 'members')[i, 0][s].mean():.0f}")


if __name__ == "__main__":
    for fn in (examples, detail, calibration, bias_map, fss, numbers):
        fn()
