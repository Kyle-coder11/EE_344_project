# EE 344 — CVAE Super-Resolution on Fruits-360

A conditional VAE (VarSR-style) that upscales fruit images. It encodes the low-res image, samples a
spatial latent `z`, and decodes the high-res detail. Because `z` can be resampled, one input gives
**several plausible outputs**, which a normal CNN upscaler can't do.

## Current capabilities

| Task | Config | Status |
|---|---|---|
| ×4 CVAE, 25→100 (Fruits-360 100×100, 20 train + 4 held-out classes) | `configs/cvae_x4.yaml` | ✅ Trains end to end on Colab (midterm) |
| CNN-L1 baseline (same network, no latent) | `configs/cnn_x4.yaml` | ✅ Code ready |
| ×2 CVAE, 100→200, trained on **real 200×200** images (original-size branch) | `configs/cvae_x2_200.yaml` | 🆕 Code ready, not yet run on Colab |
| Same ×2 setup at batch 192 for GPUs with ≥ 22 GB (L4/A100) | `configs/cvae_x2_200_b192.yaml` | 🆕 Code ready |
| Upscale your own images, or real 100×100 dataset images → 200×200 | `vaesr.eval.upscale` | ✅ |
| Metrics: PSNR (full + fruit-masked), sample diversity | `vaesr.eval.evaluate` | ✅ |
| LPIPS loss | `--set loss.lpips=0.1` (needs `pip install lpips`) | ✅ Optional |
| SwinIR baseline, SSIM / LPIPS metrics, fruit classifier, class-conditioning ablation | — | ⏳ Not started |

## How to run (Colab)

There is no GitHub sync to Colab. The code reaches Colab through Google Drive:

1. Sync `vaesr/` and `configs/` to Drive (Google Drive for Desktop), or upload `ee344_code.zip` containing both folders.
2. Open `colab.ipynb` and run the cells in order: GPU check → mount Drive → copy code → **pick `CONFIG`** → data → smoke test → full run → results.
3. Checkpoints, logs and figures are saved to `MyDrive/EE344/runs/<name>/`. Training resumes automatically from the last checkpoint.

Command-line equivalents:

```bash
python -m vaesr.data.prepare  --config configs/cvae_x4.yaml
python -m vaesr.train         --config configs/cvae_x4.yaml [--set train.steps=500 name=smoke]
python -m vaesr.eval.evaluate --config configs/cvae_x4.yaml
python -m vaesr.eval.upscale  --config configs/cvae_x4.yaml [--input my_images/] [--layout best]
python -m vaesr.eval.upscale  --config configs/cvae_x2_200.yaml --native-from configs/cvae_x4.yaml
```

Any config value can be overridden with `--set key=value`. Configs inherit from `configs/base.yaml`.

**Health check in `log.jsonl`:** `kl ≈ 0` means posterior collapse (the model ignores `z`). If `psnr_post` is much higher than `psnr_mean`, the latent is leaking HR detail, so raise `loss.beta_max`.

## Project hierarchy

```
344_development/
├── README.md
├── colab.ipynb                  # Colab launcher: mount Drive → copy code → prepare → train → results
├── pyproject.toml               # `pip install -e .` makes `vaesr` importable (optional on Colab)
├── configs/                     # every experiment is a YAML file; children inherit via `base:`
│   ├── base.yaml                # shared defaults: pinned dataset commit, classes, model, loss, train
│   ├── cvae_x4.yaml             # main model, ×4 25→100
│   ├── cnn_x4.yaml              # CNN-L1 baseline (use_latent: false)
│   ├── cvae_x2_200.yaml         # ×2 100→200 on real 200×200 GT, batch 64
│   └── cvae_x2_200_b192.yaml    # same, batch 192 for ≥ 22 GB GPUs
└── vaesr/                       # the Python package (all entry points are `python -m vaesr...`)
    ├── config.py                # YAML loading, `base:` inheritance, --set overrides
    ├── paths.py                 # data/output locations: Colab (VM disk + Drive) vs local; env overrides
    ├── losses.py                # masked L1, KL with β warm-up, optional LPIPS
    ├── train.py                 # ENTRY: resumable training → runs/<name>/
    ├── data/
    │   ├── download.py          # pinned sparse checkout of only the configured classes
    │   ├── prepare.py           # ENTRY: splits → one uint8 tensor file (+ Drive cache)
    │   ├── degrade.py           # THE one downsample/bicubic/mask op, used everywhere
    │   └── dataset.py           # GPU batches (lr, hr, mask, label) with random flips
    ├── models/
    │   └── cvae.py              # CVAE: LR encoder, prior, posterior, decoder (+ global bicubic residual)
    └── eval/
        ├── metrics.py           # PSNR (full + masked), pairwise diversity
        ├── evaluate.py          # ENTRY: metrics.json + eval_test/heldout.png
        └── upscale.py           # ENTRY: super-resolve any images / demo figures
```

The empty `baselines/`, `data/`, `eval/`, `models/` and `notebooks/` folders at the root are placeholders for Week 2–3 work, such as the SwinIR baseline and the report figures. `project_plan.md` is the full spec. It is git-ignored and kept locally.

**Where things go at runtime (Colab):**

```
/content/datasets/                    # VM disk, rebuilt each session (fast)
├── fruits-360-100x100/               # raw images (sparse checkout)
└── prepared/<prepared_name>.pt       # all splits in one tensor file

MyDrive/EE344/                        # persistent
├── cache/<prepared_name>.pt          # Drive copy of the prepared file → skips re-download
└── runs/<name>/
    ├── config.yaml, log.jsonl, ckpt_last.pt
    ├── samples/step_*.png            # sample grid every eval_every steps
    ├── metrics.json                  # only if eval.metrics: true
    ├── eval_test.png, eval_heldout.png
    └── upscaled/, upscaled_native/   # from vaesr.eval.upscale
```

Locally, the same paths fall under `<repo>/datasets` and `<repo>/outputs`. Set `VAESR_DATA`, `VAESR_OUT` or `VAESR_CACHE` to override them.

## Changelog

**Since midterm (uncommitted, through 2026-11-28)**
- **New ×2 100→200 pipeline** using real 200×200 ground truth from the Fruits-360 original-size branch (pinned `d08d3d5b`). The crops are padded with white to a square, not stretched. It has its own 20 + 4 class list, because class names differ between the two branches.
- `data.hr_size` config key. `prepare.py` handles any image size and leaves the existing 100×100 cache valid.
- **Faster training:** bf16 on A100/L4 (fp16 + GradScaler stays on T4), `channels_last`, fused AdamW, TF32, optional `train.compile`. Logs now show the GPU name and peak memory (`mem_gb`).
- `train.val_images: 0` and `eval.metrics: false` save only images and skip metrics (used by the ×2 runs).
- `upscale.py`:
  - `--native-from` upscales real dataset images that have no ground truth.
  - `--layout best` produces a 4-column figure (bicubic | mean | best sample | input).
  - `--latest N` picks the newest run that takes N×N inputs.
  - `--dpi` sets the figure resolution.
- Resuming a run now uses the config's learning rate instead of the one stored in the checkpoint.
- Focus is currently on **image generation**. Validation and benchmark metrics are off unless someone asks for them.

**2026-11-14: Midterm report (`ce7d999`)**
- Added `vaesr/eval/upscale.py` (super-resolve arbitrary images) and expanded the Colab notebook.

**2026-11-12: Initial commit (`7f4807e`)**
- ×4 CVAE and CNN-L1 baseline, pinned sparse dataset download, on-the-fly bicubic degradation, masked L1 + KL loss, PSNR/diversity evaluation.
