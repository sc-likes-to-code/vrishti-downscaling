"""Build the release package: final models, geography, code to run them. No rainfall or weather records.

  python scripts/build_release.py      # -> outputs/release/vrishti-v1.0/ and outputs/release/vrishti-v1.0.zip
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from check_budget import enforce

from vrishti import data

VERSION = "v1.0"
OUT = ROOT / "outputs" / "release" / f"vrishti-{VERSION}"
CODE = ["grids.py", "constants.py", "arco.py", "models/__init__.py", "models/context_encoder.py", "models/edm.py",
        "models/layers.py", "models/unet.py"]
WEIGHTS = {"unet.pt": "unet_pow025", "diffusion.pt": "diffusion_pow025"}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    enforce(quiet=True)
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "vrishti_model/models").mkdir(parents=True)
    known = dict(reversed(line.split()) for line in (ROOT / "results/checkpoints.sha256").read_text().splitlines())
    for name, ck in WEIGHTS.items():
        src = f"checkpoints/{ck}/best_ema_fp16.pt"
        shutil.copyfile(ROOT / src, OUT / name)
        assert sha(OUT / name) == known[src], f"{src} is not the published model"
    (OUT / "vrishti_model/__init__.py").write_text('"""Vrishti model code."""\n', newline="\n")
    for f in CODE:
        t = (ROOT / "vrishti" / f).read_text(encoding="utf-8")
        t = t.replace("from vrishti.", "from vrishti_model.").replace("from vrishti ", "from vrishti_model ")
        assert "import vrishti" not in t
        (OUT / "vrishti_model" / f).write_text(t, encoding="utf-8", newline="\n")
    st, fit = np.load(ROOT / "data/static.npz"), np.load(ROOT / "data/ivt_arco_fit.npz")
    np.savez_compressed(OUT / "geography.npz", land_mask=data.land_mask(), transport_slope=fit["slope"],
                        transport_intercept=fit["intercept"],
                        **{k: st[k] for k in ("orography_m", "standard_deviation_of_orography", "land_sea_mask")})
    for f in sorted((ROOT / "release").iterdir()):
        if f.is_file():
            shutil.copyfile(f, OUT / f.name)
    files = sorted(p for p in OUT.rglob("*") if p.is_file())
    sums = "".join(f"{sha(p)}  {p.relative_to(OUT).as_posix()}\n" for p in files)
    (OUT / "SHA256SUMS.txt").write_text(sums, newline="\n")
    zpath = OUT.parent / f"{OUT.name}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(p for p in OUT.rglob("*") if p.is_file()):
            z.write(p, f"{OUT.name}/{p.relative_to(OUT).as_posix()}")
    print(f"{OUT}: {len(files) + 1} files; {zpath.name} {zpath.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
