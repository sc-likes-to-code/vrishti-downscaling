# Vrishti — project notes for Claude

Spec: `docs/rainfall-downscaling-plan.md`. Progress: `docs/ROADMAP.md` (update checkboxes as work lands). Decisions: `docs/DECISIONS.md` (add an entry for any non-obvious choice).

## Hard constraints (never violate)
- Project folder ≤ 5 GB; alarm at 4.8 GB (raised from 3 GB, D009). Run `python scripts/check_budget.py` before anything that writes data/checkpoints.
- No raw downloads persisted. IMD: temp dir per year, deleted. ERA5: streamed with `token="anon"`, no `simplecache::`.
- No sign-up services (no W&B, Kaggle, CDS). Logging = TensorBoard/CSV.
- 8 GB GPU, 16 GB RAM. Log `torch.cuda.max_memory_allocated()` for every stage.
- GPU first (D010): training, sampling, metrics and any heavy array maths run on CUDA via `vrishti.device.get_device()`, which raises if CUDA is missing. CPU is only for I/O and tiny tests (`VRISHTI_ALLOW_CPU=1`).
- Test years 2016–2022 are touched once, at the end. Normalisation stats from 1981–2010 only.

## Environment
- venv: `E:\venvs\vrishti` (Python 3.13). Run things as `E:/venvs/vrishti/Scripts/python ...`.
- Windows; no torch.compile / flash-attn / bitsandbytes.

## Conventions
- All grids come from `vrishti/grids.py`. Latitude ascending everywhere (plot with `origin="lower"`).
- Target grid 136×136 at 0.25°, lat 6.5→40.25, lon 66.5→100.25. Coarse 31×31 at 1.5°, lat 0→45, lon 58.5→103.5.
- Stored rainfall: float16 mm/day; NaN = outside IMD land mask.
- `ruff` clean, `pytest` passing, fixed seeds.

## Long GPU runs (training, test sampling)
- Launch detached so they survive a chat-session restart, hidden, with the Intel Fortran console handler disabled (otherwise numpy/torch's MKL runtime aborts with `forrtl: error (200) ... window-CLOSE event`):
  ```powershell
  $s = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
  Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = 'cmd.exe /c "set FOR_DISABLE_CONSOLE_CTRL_HANDLER=1&& E:\venvs\vrishti\Scripts\python.exe -u -W ignore -m vrishti.train_diffusion > runs\diffusion\stdout.log 2>&1"'; CurrentDirectory = 'E:\MY PROJECTS\Vrishti'; ProcessStartupInformation = $s }
  ```
- Training scripts save `last.pt` periodically and resume from it automatically; rerunning the same command continues the run.
- Do not run GPU tests while a training run is using the card (contention crashed pytest once); use `CUDA_VISIBLE_DEVICES=` for CPU-only tests.
