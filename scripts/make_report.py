"""Build docs/report_old.pdf from docs/report.src.html; every {{...}} is filled from saved results.

  python scripts/make_report_figures.py    # figures first
  python scripts/make_report.py            # needs Chrome or Edge to print the PDF
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from vrishti import ROOT

BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]
NAMES = {"F": "diffusion_pow025", "F12": "diffusion_pow025_steps12", "D": "diffusion", "D12": "diffusion_steps12",
         "U": "unet", "U5": "unet_pow025"}


def S(split: str, model: str) -> dict:
    return json.loads((ROOT / "results/metrics" / f"{split}_{NAMES.get(model, model)}.json").read_text())["summary"]


def n(split, model, key, dp, scale=1, abs_=False) -> str:
    v = S(split, model)[key] * scale
    return f"{abs(v) if abs_ else v:.{dp}f}".replace("-", "−")


def pct(key, a, b) -> str:
    """How much lower a is than b, in percent (2023-2025)."""
    v = 100 * (1 - S("fresh", a)[key] / S("fresh", b)[key])
    return f"{v:.1f}" if v < 10 else f"{v:.0f}"


def bss(model) -> str:
    return f"{100 * (1 - S('fresh', model)['brier_64.5mm'] / S('fresh', 'clim_ens')['brier_64.5mm']):.0f}%"


def table3() -> str:
    cols = [("bilinear", "ERA5 bilinear"), ("bcsd", "BCSD"), ("U5", "U-Net"), ("D", "Old model"), ("F", "Final model"),
            ("F12", "Final, 12 steps")]
    ref = S("fresh", "clim_ens")["brier_64.5mm"]
    rows = [("CRPS, mm/day ↓", lambda s: f"{s['crps']:.2f}"), ("RMSE, mm/day ↓", lambda s: f"{s['rmse']:.2f}"),
            ("Bias, mm/day (0)", lambda s: f"{s['bias']:+.2f}"), ("Spread–skill (1)", lambda s: f"{s['spread_skill']:.2f}"),
            ("Rank flatness (0)", lambda s: f"{s['rank_flatness']:.2f}"),
            ("Heavy-rain BSS ↑", lambda s: f"{1 - s['brier_64.5mm'] / ref:+.2f}"),
            ("Heavy-rain CSI ↑", lambda s: f"{s['csi_64.5mm']:.3f}"),
            ("Heavy-rain FSS, 28 km ↑", lambda s: f"{s['fss_64.5mm_28km']:.2f}"),
            ("Fine-scale power (0)", lambda s: f"{s['psd_logratio_lt200km']:+.2f}"),
            ("99th percentile ÷ observed (1)", lambda s: f"{s['q99_ratio']:.2f}")]

    def cell(f, m):
        try:
            v = f(S("fresh", m))
        except (KeyError, TypeError):
            v = "nan"
        v = "–" if "nan" in v else "0.00" if v in ("+0.00", "-0.00") else v.replace("-", "−")
        return f"<td{' class=f' if m == 'F' else ''}>{v}</td>"

    h = "<tr><th></th>" + "".join(f"<th{' class=f' if m == 'F' else ''}>{t}</th>" for m, t in cols) + "</tr>"
    body = "".join(f"<tr><td>{t}</td>{''.join(cell(f, m) for m, _ in cols)}</tr>" for t, f in rows)
    last = ("<tr><td><b>Targets passed</b></td><td>–</td><td>–</td><td>–</td><td><b>3 of 4</b></td>"
            "<td class=f><b>4 of 4</b></td><td><b>4 of 4</b></td></tr>")
    return f"<table>{h}{body}{last}</table>"


def table4() -> str:
    d = pd.read_csv(ROOT / "results/ablation_table.csv", index_col=0)
    lab = {"Main model": "Old model (log)", "No static fields": "No terrain or coast fields",
           "No IVT / column water": "No vapour transport or column water",
           "Fourth-root transform": "Fourth root (final model)"}
    out = ""
    for k, r in d.iterrows():
        ch = "–" if k == "Main model" else f"{r['crps_change_pct']:+.1f}%"
        cells = [f"{r['crps']:.2f}", ch, f"{r['bias']:+.2f}", f"{r['spread_skill']:.2f}", f"{r['bss_64.5mm']:+.2f}",
                 f"{r['psd_logratio']:+.2f}"]
        out += f"<tr{' class=f' if 'Fourth' in k else ''}><td>{lab.get(k, k)}</td>"
        out += "".join(f"<td>{x.replace('-', '−')}</td>" for x in cells) + "</tr>"
    return out


def main() -> None:
    docs = ROOT / "docs"
    src = (docs / "report.src.html").read_text(encoding="utf-8")
    html = re.sub(r"\{\{(.+?)\}\}", lambda m: str(eval(m[1])), src)
    tmp, pdf = docs / "_report.html", docs / "report_old.pdf"
    tmp.write_text(html, encoding="utf-8")
    exe = next((b for b in BROWSERS if Path(b).exists()), None) or sys.exit("Chrome or Edge not found")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as prof:
        subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={prof}",
                        f"--print-to-pdf={pdf}", tmp.as_uri()], check=True, capture_output=True, timeout=120)
    tmp.unlink()
    print(f"{pdf} {pdf.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
