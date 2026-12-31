"""Phase 6 GPU queue (D018): sampling ablations, then the four retraining ablations, each scored on validation.

Resumable: a step is skipped when its output exists, and the trainers resume from last.pt, so rerunning this
script after a restart continues where it stopped. Steps run one at a time (one GPU job at a hand).

  python scripts/run_phase6.py [--wait-for runs/eval_test_secondary.log]
Log: runs/phase6.log (this queue) plus each step's own log in runs/.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
CK = ROOT / "checkpoints"
RES = ROOT / "results"


def trained(name: str) -> bool:
    return (CK / name / "best_ema_fp16.pt").exists() and not (CK / name / "last.pt").exists()


def steps() -> list[tuple[str, list[str], callable]]:
    q = [("sampling ablations (steps, ensemble size)", [PY, "-u", "-W", "ignore", "scripts/ablate_sampling.py"],
          lambda: (RES / "ablation_ensemble_size.csv").exists())]
    for ab in ("direct", "nostatic", "noflux", "pow025"):
        if ab != "direct":
            q.append((f"train unet_{ab}", [PY, "-u", "-W", "ignore", "-m", "vrishti.train_unet", "--config",
                                           f"configs/ablations/unet_{ab}.yaml"], lambda ab=ab: trained(f"unet_{ab}")))
        q.append((f"train diffusion_{ab}", [PY, "-u", "-W", "ignore", "-m", "vrishti.train_diffusion", "--config",
                                            f"configs/ablations/diffusion_{ab}.yaml"],
                  lambda ab=ab: trained(f"diffusion_{ab}")))
        models = f"diffusion_{ab}" if ab == "direct" else f"unet_{ab},diffusion_{ab}"
        q.append((f"evaluate {models} on validation", [PY, "-u", "-W", "ignore", "-m", "vrishti.eval", "--model", models],
                  lambda ab=ab: (RES / "metrics" / f"val_diffusion_{ab}.json").exists()))
    return q


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    with (ROOT / "runs" / "phase6.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-for", default="", help="log file whose last line must be 'done' before starting")
    args = ap.parse_args()
    if args.wait_for:
        w = ROOT / args.wait_for
        log(f"waiting for {args.wait_for} to finish")
        while not (w.exists() and "done" in w.read_text(errors="ignore").split()[-1:]):
            time.sleep(60)
    for i, (title, cmd, done) in enumerate(steps(), 1):
        if done():
            log(f"[{i}] skip (already done): {title}")
            continue
        out = ROOT / "runs" / f"phase6_{i:02d}.log"
        log(f"[{i}] start: {title}  -> {out.name}")
        t0 = time.time()
        with out.open("a", encoding="utf-8") as f:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        if rc != 0 or not done():
            log(f"[{i}] FAILED (exit {rc}) after {(time.time() - t0) / 60:.0f} min: {title}; queue stopped")
            sys.exit(1)
        log(f"[{i}] done in {(time.time() - t0) / 60:.0f} min: {title}")
    log("phase 6 queue complete")


if __name__ == "__main__":
    main()
