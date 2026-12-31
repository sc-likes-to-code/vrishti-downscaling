"""GPU device policy (D010): heavy work runs on the RTX 4060, never silently on the CPU.

`get_device()` returns the CUDA device and raises if CUDA is unavailable. The only escape hatch
is the environment variable VRISHTI_ALLOW_CPU=1, meant for unit tests on tiny arrays and CI.
"""

from __future__ import annotations

import os

import torch

_ANNOUNCED = False


def get_device(verbose: bool = True) -> torch.device:
    global _ANNOUNCED
    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        if verbose and not _ANNOUNCED:
            p = torch.cuda.get_device_properties(dev)
            print(f"[vrishti] device: {p.name} ({p.total_memory / 2**30:.1f} GiB)", flush=True)
            _ANNOUNCED = True
        return dev
    if os.environ.get("VRISHTI_ALLOW_CPU") == "1":
        if verbose and not _ANNOUNCED:
            print("[vrishti] WARNING: CUDA unavailable, running on CPU (VRISHTI_ALLOW_CPU=1)", flush=True)
            _ANNOUNCED = True
        return torch.device("cpu")
    raise RuntimeError(
        "CUDA is not available. Vrishti runs heavy work on the GPU (D010). Check the CUDA build of torch "
        "(`python -c \"import torch; print(torch.version.cuda)\"`) and the NVIDIA driver. "
        "Set VRISHTI_ALLOW_CPU=1 only for tiny tests."
    )


def peak_memory_gib(dev: torch.device) -> float:
    """Peak allocated GPU memory since the last reset, in GiB (0 on CPU)."""
    return torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else 0.0
