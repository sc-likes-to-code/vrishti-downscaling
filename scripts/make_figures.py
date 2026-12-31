"""Phase 6 figures, ablation table and case-study numbers, from saved results only (no model is run).

  python scripts/make_figures.py            # everything
  python scripts/make_figures.py fig3 fig8  # a subset

Reads results/ and outputs/test_*.npz; writes results/figures/fig*.png, results/ablation_table.csv and
results/case_studies.csv. Array I/O and plotting only, so it runs on the CPU (D010).
"""

from __future__ import annotations

import json
import sys
from functools import cache, lru_cache

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vrishti import ROOT, data
from vrishti.grids import TARGET_LAT, TARGET_LON
from vrishti.plotting import AXIS, INK, INK2, rain_bar, show_map

FIG = ROOT / "results" / "figures"
# entity -> (label, colour, linestyle, marker); the same everywhere
MODELS = {
    "diffusion": ("Diffusion", "#257de0", "-", "o"),
    "unet": ("U-Net", "#f47230", "--", "s"),
    "bcsd": ("BCSD", "#00b894", "-.", "^"),
    "bilinear": ("ERA5 bilinear", "#f2a600", ":", "D"),
}
BLUE = MODELS["diffusion"][1]
# Kerala 2018 is named in the plan; the other two are the wettest observed day in each box over 2016-2022,
# restricted to the wettest 3-day spell. name -> (title, peak day, lat/lon box)
CASES = {
    "kerala_2018": ("Kerala floods", "2018-08-16", (8.25, 12.75, 74.75, 77.5)),
    "assam_2022": ("Assam–Meghalaya floods", "2022-06-17", (24.0, 28.0, 89.75, 96.0)),
    "bihar_2019": ("Bihar floods", "2019-09-29", (24.25, 27.5, 83.5, 88.25)),
}
ABLATIONS = {
    "diffusion": ("Main model", "unet"),
    "diffusion_direct": ("No U-Net first guess", None),
    "diffusion_nostatic": ("No static fields", "unet_nostatic"),
    "diffusion_noflux": ("No IVT / column water", "unet_noflux"),
    "diffusion_pow025": ("Fourth-root transform", "unet_pow025"),
}

def load(split: str, name: str) -> dict:
    return json.loads((ROOT / "results" / "metrics" / f"{split}_{name}.json").read_text())


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}.png")


@lru_cache(maxsize=1)
def test_obs():
    return data.imd("test")


@cache
def saved(name: str, key: str) -> np.ndarray:
    with np.load(ROOT / "outputs" / f"test_{name}.npz") as z:
        a = z[key].astype(np.float32)
    assert len(a) == len(test_obs()[1]), name
    return a


def field(name: str, day: int, key: str = "members", member: int = 0) -> np.ndarray:
    """(136, 136) map, NaN off land."""
    mask = data.land_mask()
    out = np.full(mask.shape, np.nan, np.float32)
    a = saved(name, key)
    out[mask] = a[day, member] if key == "members" else a[day]
    return out


def day_index(day: str) -> int:
    return int(test_obs()[1].get_loc(pd.Timestamp(day)))


def fig1():
    """Whole-India example day."""
    i = day_index("2018-08-16")
    panels = [("Observed (IMD, 0.25°)", test_obs()[0][i]), ("ERA5 input, bilinear", field("bilinear", i)),
              ("U-Net", field("unet", i)), ("Diffusion, member 1", field("diffusion", i)),
              ("Diffusion, member 2", field("diffusion", i, member=1)),
              ("Diffusion, 90th percentile", field("diffusion", i, "p90"))]
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 7.4), layout="constrained")
    for ax, (t, a) in zip(axes.flat, panels):
        im = show_map(ax, a)
        ax.set_title(t)
    rain_bar(fig, im, axes)
    fig.suptitle("16 August 2018: the diffusion model adds realistic fine-scale detail that ERA5 and the U-Net lack",
                 x=0.01, ha="left", fontsize=11.5, fontweight="semibold")
    save(fig, "fig1_example_day")


def fig2():
    """Case studies."""
    cols = ["Observed (IMD)", "ERA5 bilinear", "BCSD", "U-Net", "Diffusion, member 1", "Diffusion, p90"]
    fig, axes = plt.subplots(3, 6, figsize=(12.5, 6.8), layout="constrained")
    for row, (title, day, box) in zip(axes, CASES.values()):
        i = day_index(day)
        arrs = [test_obs()[0][i], field("bilinear", i), field("bcsd", i), field("unet", i), field("diffusion", i),
                field("diffusion", i, "p90")]
        for ax, a in zip(row, arrs):
            im = show_map(ax, a, box)
        row[0].text(-0.06, 0.5, f"{title}\n{pd.Timestamp(day):%d %b %Y}", transform=row[0].transAxes, rotation=90,
                    ha="right", va="center", fontsize=9, fontweight="semibold")
    for ax, t in zip(axes[0], cols):
        ax.set_title(t)
    rain_bar(fig, im, axes)
    fig.suptitle("Three flood days in the test years (black box: area used in results/case_studies.csv)",
                 x=0.01, ha="left", fontsize=11.5, fontweight="semibold")
    save(fig, "fig2_case_studies")


def case_table() -> pd.DataFrame:
    """Peak-day numbers over land cells in each box. The 4 saved members are shown individually."""
    obs, _ = test_obs()
    mask, rows = data.land_mask(), []
    for key, (title, day, (a, b, c, d)) in CASES.items():
        i = day_index(day)
        box = (TARGET_LAT[:, None] >= a) & (TARGET_LAT[:, None] <= b) & (TARGET_LON >= c) & (TARGET_LON <= d)
        sel = box & mask
        src = {"IMD": obs[i], "bilinear": field("bilinear", i), "bcsd": field("bcsd", i), "unet": field("unet", i)}
        src |= {f"diffusion_m{m + 1}": field("diffusion", i, member=m) for m in range(4)}
        for n, f in src.items():
            v, o = f[sel], obs[i][sel]
            hit = ((v >= 64.5) & (o >= 64.5)).sum()
            rows.append({"case": key, "day": day, "source": n, "cells": int(sel.sum()), "area_mean_mm": v.mean(),
                         "max_cell_mm": v.max(), "heavy_area_pct": 100 * (v >= 64.5).mean(),
                         "heavy_pod": hit / (o >= 64.5).sum()})
        lo, hi = field("diffusion", i, "p10")[sel], field("diffusion", i, "p90")[sel]
        rows.append({"case": key, "day": day, "source": "diffusion_p10_p90_cell_coverage_pct",
                     "cells": int(sel.sum()), "area_mean_mm": 100 * ((o >= lo) & (o <= hi)).mean()})
    df = pd.DataFrame(rows)
    df.round(3).to_csv(ROOT / "results" / "case_studies.csv", index=False)
    return df


def fig3():
    """Power spectra."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    p = load("test", "diffusion")["extras"]["psd"]
    ax.loglog(p["wavelength_km"], p["obs"], color=INK, lw=2.4, label="Observed (IMD)", zorder=5)
    for n, (lab, c, ls, _) in MODELS.items():
        q = load("test", n)["extras"]["psd"]
        ax.loglog(q["wavelength_km"], q["fcst"], color=c, ls=ls, label=lab)
    ax.axvspan(min(p["wavelength_km"]), 200, color=INK, alpha=0.04, lw=0)
    ax.text(195, ax.get_ylim()[1] * 0.6, "scored range,\nbelow 200 km", color=INK2, fontsize=8, va="top", ha="left")
    ax.invert_xaxis()
    ticks = [1000, 500, 200, 100, 60]
    ticks = [t for t in ticks if min(p["wavelength_km"]) <= t <= max(p["wavelength_km"])]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set(xlabel="Wavelength (km), finer detail to the right", ylabel="Rainfall power",
           title="Below 200 km only the diffusion model is near observed power (test)")
    ax.legend(loc="lower left")
    save(fig, "fig3_power_spectra")


def fig4():
    """FSS against neighbourhood size."""
    km = [28, 83, 139, 194]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), sharey=True, layout="constrained")
    for ax, thr, t in zip(axes, ("10", "64.5"), ("Rain of 10 mm/day or more", "Heavy rain, 64.5 mm/day or more")):
        for n, (lab, c, ls, mk) in MODELS.items():
            s = load("test", n)["summary"]
            ax.plot(km, [s[f"fss_{thr}mm_{k}km"] for k in km], color=c, ls=ls, marker=mk, ms=6.5, mec="white",
                    mew=1.2, label=lab)
        ax.set(title=t, xlabel="Neighbourhood width (km)", xticks=km, ylim=(0, 1))
    axes[0].set_ylabel("Fractions skill score (1 = perfect)")
    axes[1].legend(loc="upper left", ncols=2)
    fig.suptitle("Placement of rain, scored per single map (test 2016–2022)", x=0.01, ha="left", fontsize=11.5,
                 fontweight="semibold")
    save(fig, "fig4_fss")


def fig5():
    """Calibration: rank histogram and reliability."""
    e = load("test", "diffusion")["extras"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.9), layout="constrained")
    rh = np.array(e["rank_hist"])
    a.bar(range(1, len(rh) + 1), rh * 100, width=0.78, color=BLUE)
    a.axhline(100 / len(rh), color=INK, lw=1)
    a.text(len(rh) / 2 + 0.5, 100 / len(rh) + 0.12, "perfectly calibrated", ha="center", fontsize=8, color=INK2)
    a.grid(axis="x", visible=False)
    a.set(title="Where the observation ranks among 16 members", xlabel="Rank (1 = below all members)",
          ylabel="Share of cell-days (%)", xticks=[1, 5, 9, 13, 17])
    r = e["reliability_64.5mm"]
    p, o, n = (np.array(r[k], float) for k in ("p_mean", "o_freq", "count"))
    ok = n >= 200
    b.plot([0, 1], [0, 1], color=INK, lw=1)
    b.text(0.5, 0.4, "perfectly reliable", fontsize=8, color=INK2)
    b.plot(p[ok], o[ok], color=BLUE, marker="o", ms=7, mec="white", mew=1.4)
    b.set(title="Heavy-rain probabilities (64.5 mm or more)", xlabel="Forecast probability",
          ylabel="Observed frequency", xlim=(0, 1), ylim=(0, 1))
    b.set_aspect("equal")
    fig.suptitle("The ensemble is too narrow and too dry: too many observations rank above all 16 members (test)",
                 x=0.01, ha="left", fontsize=11.5, fontweight="semibold")
    save(fig, "fig5_calibration")


def fig6():
    """Rain distribution."""
    fig, ax = plt.subplots(figsize=(6.4, 4))
    lv = load("test", "diffusion")["extras"]["qq"]["levels"][1:]  # skip the median: nearly dry, so its ratio is meaningless
    x = np.arange(len(lv))
    for n, (lab, c, ls, mk) in MODELS.items():
        q = load("test", n)["extras"]["qq"]
        r = np.array(q["fcst"][1:]) / np.array(q["obs"][1:])
        ax.plot(x, r, color=c, ls=ls, marker=mk, ms=7, mec="white", mew=1.3, label=lab)
    ax.axhline(1, color=INK, lw=1)
    ax.set(xticks=x, xticklabels=[f"{100 * v:g}th" for v in lv], xlabel="Rainfall percentile (land cell-days)",
           ylabel="Model ÷ observed", title="Diffusion underestimates heavy rain, less than the U-Net does (test)")
    ax.set_ylim(0.45, 1.1)
    ax.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    save(fig, "fig6_distribution")


def fig7():
    """Sampling ablations."""
    st = pd.read_csv(ROOT / "results" / "ablation_steps.csv")
    en = pd.read_csv(ROOT / "results" / "ablation_ensemble_size.csv")
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.3), layout="constrained")
    x = range(len(st))
    for ax, k, t, band in ((axes[0], "crps", "CRPS (lower is better)", None),
                           (axes[1], "spread_skill", "Spread–skill", (0.8, 1.2)),
                           (axes[2], "psd_logratio_lt200km", "Fine-scale power (0 = observed)", (-0.15, 0.15))):
        if band:
            ax.axhspan(*band, color="#008a17", alpha=0.10, lw=0)
            ax.text(0.98, 0.03 if k == "psd_logratio_lt200km" else 0.97, "target range", transform=ax.transAxes,
                    ha="right", va="bottom" if k == "psd_logratio_lt200km" else "top", fontsize=8, color=INK2)
        ax.plot(x, st[k], color=BLUE, marker="o", ms=7, mec="white", mew=1.4)
        ax.set(title=t, xlabel="Sampling steps", xticks=list(x), xticklabels=st["steps"])
    axes[0].set_ylim(3.74, 3.805)
    axes[1].set_ylim(0.65, 1.25)
    axes[2].set_ylim(-0.2, 0.35)
    m = range(len(en))
    axes[3].errorbar(m, en["crps"], yerr=en["crps_sd_between_groups"].where(en["n_groups"] > 1), color=BLUE,
                     marker="o", ms=7, mec="white", mew=1.4, capsize=3, elinewidth=1.2)
    axes[3].set(title="CRPS by ensemble size", xlabel="Members (bar: sd between groups)", xticks=list(m),
                xticklabels=en["members"], ylim=axes[0].get_ylim())
    fig.suptitle("12 sampling steps meets both targets; more members do not change CRPS (validation, 122 days)",
                 x=0.01, ha="left", fontsize=11.5, fontweight="semibold")
    save(fig, "fig7_sampling")


def ablation_table() -> pd.DataFrame:
    ref = load("val", "clim_ens")["summary"]["brier_64.5mm"]
    rows = {}
    for n, (lab, u) in ABLATIONS.items():
        if not (ROOT / "results" / "metrics" / f"val_{n}.json").exists():
            print(f"  (missing val_{n}.json)")
            continue
        s = load("val", n)["summary"]
        rows[lab] = {"crps": s["crps"], "rmse": s["rmse"], "bias": s["bias"], "spread_skill": s["spread_skill"],
                     "rank_flatness": s["rank_flatness"], "bss_64.5mm": 1 - s["brier_64.5mm"] / ref,
                     "auc_64.5mm": s["auc_64.5mm"], "csi_64.5mm": s["csi_64.5mm"],
                     "psd_logratio": s["psd_logratio_lt200km"], "q99_ratio": s["q99_ratio"],
                     "unet_rmse": load("val", u)["summary"]["rmse"] if u else np.nan}
    df = pd.DataFrame(rows).T
    df.insert(1, "crps_change_pct", 100 * (df["crps"] / df.loc["Main model", "crps"] - 1))
    df.round(4).to_csv(ROOT / "results" / "ablation_table.csv", index_label="variant")
    return df


def fig8():
    """Retrained ablations."""
    df = ablation_table()
    cols = [("crps", "CRPS", "lower is better", None), ("bss_64.5mm", "Heavy-rain skill (BSS)", "higher is better", None),
            ("spread_skill", "Spread–skill", "shaded = target", (0.8, 1.2)),
            ("psd_logratio", "Fine-scale power", "shaded = target", (-0.15, 0.15))]
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.2), sharey=True, layout="constrained")
    y = np.arange(len(df))[::-1]
    for ax, (k, t, sub, band) in zip(axes, cols):
        if band:
            ax.axvspan(*band, color="#008a17", alpha=0.10, lw=0)
        base = df.loc["Main model", k]
        ax.axvline(base, color=AXIS, lw=1)
        ax.hlines(y, base, df[k], color=BLUE, lw=2)
        ax.scatter(df[k], y, s=70, color=[INK, *[BLUE] * (len(df) - 1)], edgecolor="white", linewidth=1.4, zorder=3)
        for yi, v in zip(y, df[k]):
            ax.annotate(f"{v:.2f}", (v, yi), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
        lo, hi = df[k].min(), df[k].max()
        pad = 0.25 * (hi - lo)
        ax.set(title=t, xlabel=sub, xlim=(lo - pad, hi + pad), ylim=(-0.5, len(df) - 0.4))
        ax.grid(axis="y", visible=False)
    axes[2].set_xlim(0.72, max(0.88, df["spread_skill"].max() + 0.03))
    axes[3].set_xlim(0, max(0.2, df["psd_logratio"].max() + 0.04))
    axes[0].set_yticks(y, df.index, color=INK)
    fig.suptitle("Retrained ablations against the main model (validation 2011–2015, one training run each)",
                 x=0.01, ha="left", fontsize=11.5, fontweight="semibold")
    save(fig, "fig8_ablations")


if __name__ == "__main__":
    want = sys.argv[1:] or [f"fig{i}" for i in range(1, 9)]
    for w in want:
        globals()[w]()
    print(case_table().round(2).to_string())
    print(ablation_table().round(3).to_string())
