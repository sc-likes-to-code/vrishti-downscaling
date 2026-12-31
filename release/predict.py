"""Make Vrishti rainfall maps for any past monsoon day (1 June to 30 September).

  python predict.py 2026-07-15                       # 16 maps, saved in maps/
  python predict.py 2026-07-15 2026-07-16 --seed 1   # several days, different random maps
  python predict.py 2026-07-15 --cpu                 # no NVIDIA GPU: works, but much slower

Each new day downloads about 120 MB of ERA5 weather data (no account needed). A small copy is kept in era5_cache/, so
running the same day again needs no download.

Not a forecast. Do not use it for warnings or safety decisions.
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from vrishti_model import grids
from vrishti_model.arco import Arco
from vrishti_model.constants import ALIGN_OFFSETS_H, ERA5_VARS, HEAVY_MM
from vrishti_model.models.edm import ResidualDenoiser, heun_sample
from vrishti_model.models.unet import Regressor

HERE = Path(__file__).resolve().parent
CREDIT = ("Contains modified Copernicus Climate Change Service information (ERA5). Neither the European Commission nor "
          "ECMWF is responsible for any use of it. Model trained on India Meteorological Department gridded rainfall.")


def check_day(text: str) -> pd.Timestamp:
    try:
        day = pd.Timestamp(text).normalize()
    except ValueError:
        sys.exit(f"{text!r} is not a date. Use year-month-day, for example 2026-07-15.")
    if day.month not in (6, 7, 8, 9):
        sys.exit(f"{day:%d %B %Y} is outside the monsoon. The model only knows 1 June to 30 September.")
    return day


def era5_day(day: pd.Timestamp, arco: list, workers: int = 24) -> np.ndarray:
    """ERA5 for one day: (8 variables, 4 times, 31, 31). `arco` holds the opened store, so it is opened at most once."""
    cache = HERE / "era5_cache" / f"{day:%Y-%m-%d}.npz"
    if cache.exists():
        return np.load(cache)["x"]
    if not arco:
        arco.append(Arco())
    times = [day + pd.Timedelta(hours=h) for h in ALIGN_OFFSETS_H]
    last = pd.Timestamp(arco[0].ds.attrs.get("valid_time_stop_era5t", arco[0].final_until)) + pd.Timedelta(hours=23)
    if times[-1] > last:
        sys.exit(f"ERA5 is not available for {day:%d %B %Y} yet. The latest day is {last:%d %B %Y}.")
    preliminary = times[-1] > arco[0].final_until + pd.Timedelta(hours=23)
    if preliminary:
        print(f"  note: ERA5 for {day:%d %B %Y} is still preliminary and may change slightly")
    print(f"  downloading ERA5 for {day:%d %B %Y} (about 120 MB)...", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        steps = list(pool.map(arco[0].step, times))
    fit = np.load(HERE / "geography.npz")
    for s in steps:  # full-column moisture transport -> the 300-1000 hPa version used in training
        s["integrated_vapor_transport"] = np.clip(
            fit["transport_slope"] * s["integrated_vapor_transport"] + fit["transport_intercept"], 0, None)
    x = np.stack([[s[v] for s in steps] for v in ERA5_VARS]).astype(np.float32)
    if not preliminary:
        cache.parent.mkdir(exist_ok=True)
        np.savez_compressed(cache, x=x)
    return x


class Vrishti:
    def __init__(self, device: str = "cuda"):
        self.dev = torch.device(device)
        unet, diff = (torch.load(HERE / f, map_location=self.dev, weights_only=True) for f in ("unet.pt", "diffusion.pt"))
        self.stats, self.edm = diff["norm_stats"], diff["config"]["edm"]
        self.unet = self._load(Regressor(**self._shape(unet)), unet)
        self.model = self._load(ResidualDenoiser(diff["sigma_data"], **self._shape(diff)), diff)
        geo, st = np.load(HERE / "geography.npz"), self.stats["static"]
        z = [(geo[k] - st[k]["mean"]) / st[k]["std"] for k in ("orography_m", "standard_deviation_of_orography")]
        self.land = geo["land_mask"]
        self.statics = np.stack([*z, geo["land_sea_mask"], self.land]).astype(np.float32)

    @staticmethod
    def _shape(ck: dict) -> dict:
        m = dict(ck["config"]["model"])
        return {**m, "chans": tuple(m["chans"]), "attn_levels": tuple(m["attn_levels"])}

    def _load(self, net, ck):
        net.load_state_dict({k: v.float() for k, v in ck["model"].items()})
        return net.to(self.dev).eval()

    def to_mm(self, z: torch.Tensor) -> np.ndarray:
        t = self.stats["target"]
        mm = (z * t["std"] + t["mean"]).clamp(min=0).pow(1 / t["power"]).cpu().numpy()
        return np.where(self.land, mm, np.nan).astype(np.float32)

    @torch.no_grad()
    def __call__(self, day: pd.Timestamp, x: np.ndarray, members: int = 16, steps: int = 12, seed: int = 0):
        """(U-Net map (136, 136), members (M, 136, 136)) in mm/day, NaN off land. x: from era5_day."""
        z = np.empty_like(x)
        for i, v in enumerate(ERA5_VARS):
            s = self.stats["inputs"][v]
            z[i] = ((np.log1p(np.clip(x[i], 0, None)) if s["log1p"] else x[i]) - s["mean"]) / s["std"]
        inputs = torch.from_numpy(z.reshape(1, -1, *z.shape[-2:])).to(self.dev)
        angle = 2 * np.pi * (day.day_of_year - 1) / 365.25
        season = np.broadcast_to(np.array([np.sin(angle), np.cos(angle)], np.float32)[:, None, None],
                                 (2, *grids.TARGET_SHAPE))
        statics = torch.from_numpy(np.concatenate([self.statics, season])[None]).to(self.dev)
        gpu = self.dev.type == "cuda"
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=gpu):
            mu = self.unet(inputs, statics).float()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=gpu):
            cond = self.model.encode(inputs, statics, mu).float()
        # one random stream for the whole day; small batches keep memory near 2 GB
        g = torch.Generator(device=self.dev).manual_seed(seed)
        out = []
        for i in range(0, members, 16):
            n = min(16, members - i)
            r = heun_sample(self.model, cond.repeat_interleave(n, dim=0), steps, self.edm["sigma_min"],
                            self.edm["sigma_max"], generator=g, bf16=gpu)
            out.append(self.to_mm(mu + r))
        return self.to_mm(mu)[0], np.concatenate(out)


def save_netcdf(path: Path, day, unet, ens, steps: int, seed: int) -> None:
    import xarray as xr

    chance = np.where(np.isfinite(unet), 100 * (ens >= HEAVY_MM).mean(0), np.nan).astype(np.float32)
    ll = ("latitude", "longitude")
    ds = xr.Dataset(
        {"rain": (("member", *ll), ens, {"units": "mm/day", "long_name": "equally likely rainfall maps"}),
         "unet": (ll, unet, {"units": "mm/day", "long_name": "U-Net single best guess"}),
         "chance_heavy": (ll, chance, {"units": "%", "long_name": f"share of members with at least {HEAVY_MM} mm"})},
        coords={"latitude": grids.TARGET_LAT, "longitude": grids.TARGET_LON, "member": np.arange(1, len(ens) + 1),
                "date": day},
        attrs={"title": "Vrishti monsoon rainfall maps", "day": "24 hours ending 08:30 IST", "steps": steps, "seed": seed,
               "warning": "Research output. Not a forecast; not for warnings or safety decisions.", "credit": CREDIT})
    ds.to_netcdf(path, encoding={v: {"zlib": True} for v in ds.data_vars})


def save_picture(path: Path, day, x, ens) -> None:
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.figure import Figure

    edges, pct = [0, 2.5, 7.5, 15.6, 35.5, 64.5, 115.6, 204.5], [0, 5, 10, 20, 40, 60, 80, 100]
    blue = ListedColormap(["#f3f3f0", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be", "#0f4a96"], over="#06152e",
                          bad="white")
    red = ListedColormap(["#f3f3f0", "#fde3d3", "#fac3a1", "#f69a68", "#e56d33", "#b84c17", "#7a2d08"], bad="white")
    land = np.isfinite(ens[0])
    fig = Figure(figsize=(11.5, 5), layout="constrained", dpi=130)
    axes = fig.subplots(1, 3)
    era5 = x[ERA5_VARS.index("total_precipitation_6hr")].sum(0)
    chance = np.where(land, 100 * (ens >= HEAVY_MM).mean(0), np.nan)
    fine, coarse = (grids.TARGET_LON, grids.TARGET_LAT), (grids.COARSE_LON, grids.COARSE_LAT)
    for ax, xy, a, cm, ed, t in ((axes[0], coarse, era5, blue, edges, "Input: ERA5 rainfall, 1.5°"),
                                 (axes[1], fine, ens[0], blue, edges, f"Vrishti: map 1 of {len(ens)}, 0.25°"),
                                 (axes[2], fine, chance, red, pct, "Vrishti: chance of heavy rain")):
        im = ax.pcolormesh(*xy, np.ma.masked_invalid(a), cmap=cm, norm=BoundaryNorm(ed, cm.N), shading="nearest")
        ax.contour(*fine, land.astype(float), [0.5], colors="#555555", linewidths=0.5)
        ax.set(xlim=(67, 98.5), ylim=(6.3, 38.2), xticks=[], yticks=[], aspect=1 / np.cos(np.deg2rad(22)))
        ax.set_title(t, loc="left", fontsize=11, fontweight="bold")
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.02, ticks=ed,
                          extend="max" if cm is blue else "neither")
        cb.ax.set_xticklabels([f"{e:g}" for e in ed], fontsize=8)
        cb.set_label("mm/day (heavy from 64.5)" if cm is blue else f"% of the {len(ens)} maps with at least 64.5 mm")
        cb.outline.set_visible(False)
    fig.get_layout_engine().set(h_pad=0.09)
    fig.suptitle(f"{day.day} {day:%B %Y}", x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.savefig(path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Vrishti rainfall maps for past monsoon days. Not a forecast.")
    ap.add_argument("days", nargs="+", help="dates such as 2026-07-15")
    ap.add_argument("--members", type=int, default=16, help="maps per day (default 16)")
    ap.add_argument("--steps", type=int, default=12, help="sampling steps (default 12, recommended)")
    ap.add_argument("--seed", type=int, default=0, help="change it to get different random maps")
    ap.add_argument("--out", type=Path, default=Path("maps"), help="output folder (default maps/)")
    ap.add_argument("--cpu", action="store_true", help="run without an NVIDIA GPU (much slower)")
    args = ap.parse_args()
    if args.members < 1 or args.steps < 2:
        ap.error("--members must be at least 1 and --steps at least 2")
    days = [check_day(d) for d in args.days]
    if not args.cpu and not torch.cuda.is_available():
        sys.exit("No NVIDIA GPU found. Install the CUDA version of PyTorch (see README), or add --cpu to run slowly.")
    model, arco = Vrishti("cpu" if args.cpu else "cuda"), []
    args.out.mkdir(parents=True, exist_ok=True)
    for day in days:
        print(f"{day.day} {day:%B %Y}", flush=True)
        x = era5_day(day, arco)
        unet, ens = model(day, x, args.members, args.steps, args.seed)
        stem = args.out / f"vrishti_{day:%Y-%m-%d}"
        save_netcdf(stem.with_suffix(".nc"), day, unet, ens, args.steps, args.seed)
        save_picture(stem.with_suffix(".png"), day, x, ens)
        means = np.nanmean(ens, axis=(1, 2))
        print(f"  average over India: {means.min():.1f} to {means.max():.1f} mm across {len(ens)} maps")
        print(f"  saved {stem}.nc and {stem}.png", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # the download library can hang at exit on Windows
