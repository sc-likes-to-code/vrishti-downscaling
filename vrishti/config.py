"""YAML config loading with an optional `base:` key (path relative to the repo), deep-merged under the file."""

from __future__ import annotations

from pathlib import Path

import yaml

from vrishti import ROOT


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    base = cfg.pop("base", None)
    return _merge(load_config(ROOT / base), cfg) if base else cfg
