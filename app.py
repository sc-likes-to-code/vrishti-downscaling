"""Offline demo: pick a monsoon day, see the ERA5 input, the observation and a fresh diffusion ensemble.

  python app.py            # http://127.0.0.1:7860, this machine only

Needs data/ and the trained checkpoints on disk (final and old model); nothing is sent to or loaded from the internet.
"""

from __future__ import annotations

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import calendar
import io
import threading
from functools import lru_cache

import gradio as gr
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from PIL import Image

from vrishti import DATA, data
from vrishti.eval.forecasts import FINAL, OLD
from vrishti.grids import COARSE_LAT, COARSE_LON
from vrishti.plotting import RAIN_CMAP, RAIN_EDGES, RAIN_NORM, rain_bar, show_map
from vrishti.predict import Downscaler

LAST = "fresh" if (DATA / "era5_fresh.zarr").exists() and (DATA / "imd_fresh.zarr").exists() else "test"
YEARS = list(range(data.SPLITS["val"][0], data.SPLITS[LAST][1] + 1))  # held-out years only
MONTHS = {"June": 6, "July": 7, "August": 8, "September": 9}
MODELS = {"Fourth-root model (final)": FINAL, "Log model (old)": OLD}
SAMPLERS = {"12 steps (recommended)": 12, "18 steps (slower)": 18}
EXAMPLES = {"Kerala floods, 16 Aug 2018": (2018, "August", 16),
            "Assam–Meghalaya floods, 17 Jun 2022": (2022, "June", 17),
            "Bihar floods, 29 Sep 2019": (2019, "September", 29),
            "North India floods, 9 Jul 2023": (2023, "July", 9),
            "Wayanad landslides, 30 Jul 2024": (2024, "July", 30)}
EXAMPLES = {k: v for k, v in EXAMPLES.items() if v[0] in YEARS}
PROB_EDGES = [0, 5, 10, 20, 40, 60, 80, 100]
PROB_CMAP = ListedColormap(["#f3f3f0", "#fde3d3", "#fac3a1", "#f69a68", "#e56d33", "#b84c17", "#7a2d08"],
                           bad="white")
SHOW16, HIDE16 = "Show all 16 maps", "Hide the 16 maps"
_lock = threading.Lock()


@lru_cache(maxsize=2)
def model(name: str = FINAL) -> Downscaler:
    return Downscaler(name=name)


@lru_cache(maxsize=32)
def predict(name: str, day: str, steps: int, seed: int):
    with _lock:
        unet, ens = model(name)(day, steps=steps, n_members=16, seed=seed)
    return unet[0], ens[0]


def make_date(year: int, month: str, day: int) -> pd.Timestamp:
    return pd.Timestamp(year=int(year), month=MONTHS[month], day=int(day))


def heavy_probability(ens: np.ndarray) -> np.ndarray:
    """Percent of members at or above 64.5 mm per cell, NaN off land."""
    return np.where(np.isfinite(ens[0]), 100.0 * (ens >= data.HEAVY_MM).mean(0), np.nan)


def make_figure(day: pd.Timestamp, obs, era5, unet, ens, label: str) -> Image.Image:
    fig = Figure(figsize=(13.6, 8.3), layout="constrained", dpi=110)
    FigureCanvasAgg(fig)
    ax = fig.subplots(2, 4)
    im = show_map(ax[0, 0], np.full_like(obs, np.nan))
    # above the map's white off-land cells, below the coastline
    ax[0, 0].pcolormesh(COARSE_LON, COARSE_LAT, era5, cmap=RAIN_CMAP, norm=RAIN_NORM, shading="nearest",
                        zorder=1.1)
    ax[0, 0].set_title("ERA5 rainfall input (1.5°)")
    show_map(ax[0, 1], obs)
    ax[0, 1].set_title("Observed (IMD, 0.25°)")
    show_map(ax[0, 2], unet)
    ax[0, 2].set_title("U-Net (single best guess)")
    pm = show_map(ax[0, 3], heavy_probability(ens))
    pm.set_norm(BoundaryNorm(PROB_EDGES, PROB_CMAP.N))
    pm.set_cmap(PROB_CMAP)
    ax[0, 3].set_title("Chance of heavy rain (≥ 64.5 mm)")
    for m in range(4):
        show_map(ax[1, m], ens[m])
        ax[1, m].set_title(f"Diffusion, member {m + 1} of 16")
    kw = {"orientation": "horizontal", "fraction": 0.05, "pad": 0.02}
    cb = fig.colorbar(im, ax=ax[1, :3], aspect=45, extend="max", ticks=RAIN_EDGES, **kw)
    cb.ax.set_xticklabels([f"{e:g}" for e in RAIN_EDGES])
    cb.set_label("Rainfall (mm/day); 64.5 = heavy, 115.6 = very heavy")
    cp = fig.colorbar(pm, ax=ax[1, 3], aspect=18, ticks=PROB_EDGES, **kw)
    cp.set_label("Chance of heavy rain (% of 16 members)")
    for c in (cb, cp):
        c.outline.set_visible(False)
    fig.suptitle(f"{day.day} {day:%B %Y}  ·  {label}", x=0.01, ha="left", fontsize=15, fontweight="semibold")
    return to_image(fig)


def to_image(fig: Figure) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    return Image.open(buf).copy()


def make_members_figure(day: pd.Timestamp, ens, label: str) -> Image.Image:
    """All 16 members in a 4 x 4 grid."""
    fig = Figure(figsize=(13.6, 15.2), layout="constrained", dpi=110)
    FigureCanvasAgg(fig)
    ax = fig.subplots(4, 4)
    for m, a in enumerate(ax.flat):
        im = show_map(a, ens[m])
        a.set_title(f"Member {m + 1}")
    rain_bar(fig, im, ax)
    fig.suptitle(f"All 16 members  ·  {day.day} {day:%B %Y}  ·  {label}", x=0.01, ha="left", fontsize=15,
                 fontweight="semibold")
    return to_image(fig)


def summary(obs, unet, ens) -> pd.DataFrame:
    land = data.land_mask()

    def stats(f):
        v = f[land]
        return v.mean(), v.max(), 100 * (v >= data.HEAVY_MM).mean()

    per = np.array([stats(m) for m in ens])
    rng = [f"{lo:.1f} to {hi:.1f}" for lo, hi in zip(per.min(0), per.max(0))]
    cols = ["Source", "Mean over India (mm)", "Wettest cell (mm)", "Area with heavy rain (%)"]
    rows = [["Observed (IMD)", *(f"{v:.1f}" for v in stats(obs))],
            ["U-Net", *(f"{v:.1f}" for v in stats(unet))],
            ["Diffusion, range of 16 members", *rng]]
    return pd.DataFrame(rows, columns=cols)


def run(year, month, day, name, sampler, seed):
    try:
        d = make_date(year, month, day)
    except (ValueError, KeyError, TypeError) as e:
        raise gr.Error(f"{day} {month} {year} is not a valid monsoon date.") from e
    if d.year not in YEARS:
        raise gr.Error(f"Choose a year from {YEARS[0]} to {YEARS[-1]}.")
    days = pd.DatetimeIndex([d])
    unet, ens = predict(MODELS[name], f"{d:%Y-%m-%d}", SAMPLERS[sampler], int(seed or 0))
    obs = data.imd_days(days)[0][0]
    shown = (f"{d:%Y-%m-%d}", name, SAMPLERS[sampler], int(seed or 0))  # what the 16-map button expands
    return (make_figure(d, obs, data.era5_daily_precip(days)[0], unet, ens, name), summary(obs, unet, ens), shown,
            False, gr.Button(SHOW16, interactive=True), gr.Image(value=None, visible=False))


def toggle_members(shown, is_open):
    """Show or hide all 16 members of the maps on screen, even if the menus have changed since."""
    if is_open:
        return False, gr.Button(SHOW16), gr.Image(value=None, visible=False)
    day, name, steps, seed = shown
    _, ens = predict(MODELS[name], day, steps, seed)
    return True, gr.Button(HIDE16), gr.Image(value=make_members_figure(pd.Timestamp(day), ens, name), visible=True)


def day_choices(year, month, day):
    n = calendar.monthrange(int(year), MONTHS[month])[1]
    return gr.Dropdown(choices=list(range(1, n + 1)), value=min(int(day), n))


ABOUT = """**How to read this.** ERA5 is a coarse global weather analysis. The U-Net turns it into one smooth best guess;
the diffusion model adds 16 equally likely versions with realistic detail. The model runs after the fact on ERA5, so
this is **not a forecast or a flood warning**.

**Models.** The fourth-root model is the final one: on 2023–2025 it passed all four accuracy and uncertainty targets.
The old log model passed three, because its range is too narrow. It is kept for comparison.

**Known limits.** On 2023–2025 the final model was about 0.9 mm/day too dry on average at 12 steps, and it still
underestimates the most extreme days. Its range is slightly too narrow, so reality falls outside it more often than it
should. It covers Indian land, June to September only. See `docs/MODEL_CARD.md`."""


def build() -> gr.Blocks:
    with gr.Blocks(title="Vrishti") as demo:
        gr.Markdown("# Vrishti\nPick a monsoon day to turn coarse ERA5 weather data into detailed rainfall maps for "
                    "India. All years shown were held out of training.")
        with gr.Row():
            year = gr.Dropdown(YEARS, value=2018, label="Year")
            month = gr.Dropdown(list(MONTHS), value="August", label="Month")
            day = gr.Dropdown(list(range(1, 32)), value=16, label="Day")
            name = gr.Dropdown(list(MODELS), value=next(iter(MODELS)), label="Model", scale=2)
            sampler = gr.Dropdown(list(SAMPLERS), value=next(iter(SAMPLERS)), label="Sampling", scale=2)
            seed = gr.Number(0, label="Random seed", precision=0, minimum=0)
        with gr.Row():
            go = gr.Button("Generate maps", variant="primary", min_width=130)
            shortcuts = [(gr.Button(k, min_width=130), v) for k, v in EXAMPLES.items()]
        image = gr.Image(label="Maps", show_label=False, format="png", interactive=False,
                         buttons=["download", "fullscreen"])  # no "share": it uploads to Hugging Face
        more = gr.Button(SHOW16, interactive=False)
        all16 = gr.Image(label="All 16 maps", show_label=False, format="png", interactive=False, visible=False,
                         buttons=["download", "fullscreen"])
        shown, is_open = gr.State(None), gr.State(False)
        table = gr.Dataframe(label="Summary over all Indian land cells", interactive=False)
        gr.Markdown(ABOUT)
        inputs, outputs = [year, month, day, name, sampler, seed], [image, table, shown, is_open, more, all16]
        go.click(run, inputs, outputs)
        more.click(toggle_members, [shown, is_open], [is_open, more, all16])
        year.input(day_choices, [year, month, day], day, show_progress="hidden")
        month.input(day_choices, [year, month, day], day, show_progress="hidden")
        for b, v in shortcuts:
            b.click(lambda v=v: (v[0], v[1], gr.Dropdown(choices=list(range(1, calendar.monthrange(
                v[0], MONTHS[v[1]])[1] + 1)), value=v[2])), None, [year, month, day]).then(run, inputs, outputs)
        demo.load(run, inputs, outputs)
    return demo


# system fonts only: Gradio's default themes fetch Google Fonts
THEME = gr.themes.Default(font=["Segoe UI", "system-ui", "sans-serif"], font_mono=["Consolas", "monospace"])

if __name__ == "__main__":
    model()
    build().launch(server_name="127.0.0.1", share=False, theme=THEME, footer_links=[])
