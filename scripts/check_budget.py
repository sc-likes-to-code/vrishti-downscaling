"""Fail if the project folder exceeds the disk budget (alarm 4.8 GB, hard cap 5.0 GB; D009).

Usage:  python scripts/check_budget.py [--quiet]
Import: from check_budget import enforce; enforce()
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALARM_GB = 4.8
CAP_GB = 5.0
SKIP_DIRS = {".git"}  # git objects still count on a real clone, but are tiny here; reported separately


def folder_bytes(root: Path) -> dict[str, int]:
    sizes: dict[str, int] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        rel = Path(dirpath).relative_to(root)
        top = rel.parts[0] if rel.parts else "."
        for f in filenames:
            try:
                sizes[top] = sizes.get(top, 0) + (Path(dirpath) / f).stat().st_size
            except OSError:
                pass
    return sizes


def enforce(quiet: bool = False) -> float:
    sizes = folder_bytes(ROOT)
    total = sum(v for k, v in sizes.items() if k not in SKIP_DIRS)
    gb = total / 1e9
    if not quiet:
        for k, v in sorted(sizes.items(), key=lambda kv: -kv[1]):
            print(f"  {k:<14} {v / 1e6:10.1f} MB")
        print(f"  {'TOTAL':<14} {gb * 1000:10.1f} MB  (alarm {ALARM_GB} GB, cap {CAP_GB} GB)")
    if gb > ALARM_GB:
        print(f"BUDGET EXCEEDED: {gb:.2f} GB > {ALARM_GB} GB alarm. Clean up before continuing.", file=sys.stderr)
        sys.exit(1)
    return gb


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quiet", action="store_true")
    enforce(ap.parse_args().quiet)
