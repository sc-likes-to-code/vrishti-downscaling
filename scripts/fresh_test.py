"""Apply the pre-registered 2023-2025 rules (docs/FRESH_TEST.md) to results/metrics/fresh_*.json."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from vrishti import ROOT

M = ROOT / "results" / "metrics"
DAYS_PER_YEAR, BLOCK, DRAWS = 122, 10, 10_000
UNETS = ("unet", "unet_pow025")


def load(name: str) -> dict:
    d = json.loads((M / f"fresh_{name}.json").read_text())
    return {**d["summary"], "daily": np.array(d["extras"]["crps_daily"])}


def targets(m: dict, ref: dict[str, dict]) -> list[bool]:
    def bss(x: dict) -> float:
        return 1 - x["brier_64.5mm"] / ref["clim_ens"]["brier_64.5mm"]

    u = [ref[n] for n in UNETS]
    psd = abs(m["psd_logratio_lt200km"])
    return [
        m["crps"] < min(*(x["crps"] for x in u), ref["bcsd"]["crps"]),
        0.8 <= m["spread_skill"] <= 1.2 and m["rank_flatness"] <= 0.25,
        bss(m) > 0 and bss(m) > max(bss(x) for x in u),
        psd <= 0.15 and psd < min(abs(x["psd_logratio_lt200km"]) for x in u),
    ]


def bootstrap_ci(diff: np.ndarray, seed: int = 0) -> tuple[float, float]:
    """95% interval of the mean daily difference; moving 10-day blocks drawn separately within each year."""
    rng = np.random.default_rng(seed)
    years = diff.reshape(-1, DAYS_PER_YEAR)
    n_blocks = -(-DAYS_PER_YEAR // BLOCK)
    starts = rng.integers(0, DAYS_PER_YEAR - BLOCK + 1, (DRAWS, len(years), n_blocks))
    idx = (starts[..., None] + np.arange(BLOCK)).reshape(DRAWS, len(years), -1)[..., :DAYS_PER_YEAR]
    means = np.stack([years[y][idx[:, y]].mean(1) for y in range(len(years))]).mean(0)
    return tuple(np.quantile(means, [0.025, 0.975]))


def main() -> None:
    ref = {n: load(n) for n in ("clim_ens", "bcsd", *UNETS)}
    cand = {n: load(n) for n in ("diffusion", "diffusion_pow025", "diffusion_steps12", "diffusion_pow025_steps12")}
    passed = {n: targets(m, ref) for n, m in cand.items()}
    for n, p in passed.items():
        m = cand[n]
        print(f"{n:<26} CRPS {m['crps']:.3f}  SS {m['spread_skill']:.3f}  flat {m['rank_flatness']:.3f}  "
              f"BSS {1 - m['brier_64.5mm'] / ref['clim_ens']['brier_64.5mm']:.3f}  PSD {m['psd_logratio_lt200km']:+.3f}  "
              f"bias {m['bias']:+.2f}  q99 {m['q99_ratio']:.2f}  targets {p}")
    diff = cand["diffusion_pow025"]["daily"] - cand["diffusion"]["daily"]
    lo, hi = bootstrap_ci(diff)
    yearly = diff.reshape(-1, DAYS_PER_YEAR).mean(1).round(3).tolist()
    print(f"fourth-root minus main CRPS: {diff.mean():+.4f}, 95% [{lo:+.4f}, {hi:+.4f}], by year {yearly}")
    pick = ("diffusion_pow025" if hi < 0 and sum(passed["diffusion_pow025"]) >= sum(passed["diffusion"])
            else "diffusion")
    p18, p12 = passed[pick], passed[f"{pick}_steps12"]
    few = sum(p12) >= sum(p18) and cand[f"{pick}_steps12"]["crps"] <= 1.005 * cand[pick]["crps"]
    out = {"model": pick, "good_enough": bool(p18[0] and p18[2] and sum(p18) >= 3), "sampling_steps": 12 if few else 18,
           "targets": {k: [bool(b) for b in v] for k, v in passed.items()},
           "crps_difference": {"mean": float(diff.mean()), "ci95": [float(lo), float(hi)], "by_year": yearly}}
    (ROOT / "results" / "fresh_test.json").write_text(json.dumps(out, indent=2))
    print(pd.Series({k: out[k] for k in ("model", "good_enough", "sampling_steps")}).to_string())


if __name__ == "__main__":
    main()
