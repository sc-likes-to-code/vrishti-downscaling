# Publishing checklist

**Nothing here happens until IMD replies and the author gives a final yes.** If IMD refuses, the models stay private.

The package is built by `python scripts/build_release.py` into `outputs/release/` (not in git): the final U-Net and diffusion model, a terrain and land-mask file, the code to run them, a model page and the licences. It contains no rainfall or weather records. `SHA256SUMS.txt` lists every file's checksum; the two model files match `results/checkpoints.sha256`.

## Before publishing
- [ ] IMD's answer is recorded in RELEASE_CHECKS.md. Follow any conditions it sets (credit wording, licence, no maps).
- [ ] Replace "awaits the reply" in the report (`docs/overleaf/main.tex`), and say the 37 scores were reproduced for the final model too. Recompile.
- [ ] Rebuild the package and run it once in a new, empty environment.

## 1. GitHub
1. Repository Settings → General → Danger Zone → Change visibility → Public.
2. Releases → Draft a new release. Tag `v1.0`, title "Vrishti v1.0". Attach `outputs/release/vrishti-v1.0.zip`. Publish.

## 2. Hugging Face (done by the author)
1. Create an account at huggingface.co, then New → Model. Name it `vrishti`, licence `cc-by-nc-4.0`.
2. Keep it **Private** until the page looks right.
3. Files → Add file → Upload files. Drag in everything inside `outputs/release/vrishti-v1.0/`, including the `vrishti_model` folder. `README.md` becomes the model page.
4. Settings → Change visibility → Public.

## 3. After publishing
- [ ] Add the GitHub release and Hugging Face links to the README.
- [ ] Open every link in a private browser window, download the package and run it.
