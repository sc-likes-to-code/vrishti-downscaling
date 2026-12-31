"""Re-score the released checkpoints on the validation years and compare with the committed numbers.

  python scripts/reproduce.py                 # full table, about 65 min on an RTX 4060 (the diffusion ensemble)
  python scripts/reproduce.py --old           # the old (2016-2022 headline) model instead of the final one
  python scripts/reproduce.py --no-diffusion  # baselines and U-Net only, under a minute

Never touches the test years (they are scored once, D017). Writes outputs/reproduction/; exits 1 on any mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys

import pandas as pd

from vrishti import ROOT

OUT = ROOT / "outputs" / "reproduction"
METRICS = ["crps", "rmse", "bias", "spread_skill", "brier_64.5mm", "csi_64.5mm", "psd_logratio_lt200km", "q99_ratio"]
# absolute tolerance = REL * |reference| + ABS; sampling on a different GPU or library version is not bit-identical
REL, ABS = 0.005, 0.002


def check_hashes() -> None:
    for line in (ROOT / "results" / "checkpoints.sha256").read_text().splitlines():
        want, path = line.split()
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != want:
            sys.exit(f"{path} is not the released checkpoint")
    print("checkpoints match results/checkpoints.sha256")


def summary(folder, name: str) -> dict:
    return json.loads((folder / "metrics" / f"val_{name}.json").read_text())["summary"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-diffusion", action="store_true")
    ap.add_argument("--old", action="store_true", help="check the old model (unet_old + diffusion_old)")
    args = ap.parse_args()
    # result files keep the old model's original names, unet and diffusion (D026)
    unet, diffusion = ("unet", "diffusion") if args.old else ("unet_pow025", "diffusion_pow025")
    models = ["clim_ens", "bilinear", "bcsd", unet] + ([] if args.no_diffusion else [diffusion])
    check_hashes()
    subprocess.run([sys.executable, "-m", "vrishti.eval", "--model", ",".join(models), "--results-dir", str(OUT)],
                   check=True, cwd=ROOT)
    rows = []
    for n in models:
        ref, new = summary(ROOT / "results", n), summary(OUT, n)
        for k in METRICS:
            a, b = ref.get(k), new.get(k)
            if a is None or pd.isna(a):  # e.g. spread of a single map
                continue
            rows.append({"model": n, "metric": k, "committed": a, "reproduced": b, "difference": b - a,
                         "ok": abs(b - a) <= REL * abs(a) + ABS})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "comparison.csv", index=False)
    print(df.round(5).to_string(index=False))
    bad = int((~df["ok"]).sum())
    print()
    print(f"{len(df) - bad} of {len(df)} numbers reproduced")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
