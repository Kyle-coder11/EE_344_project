# EE 344 — CVAE Super-Resolution: from Fruits-360 to general photos

A conditional VAE (VarSR-style) for super-resolution. It encodes the low-res image, samples a
spatial latent `z`, and decodes the high-res detail. Because `z` can be resampled, one input gives
**several plausible outputs**, which a normal CNN upscaler can't do.

## Report goal (changed on 2026-12-03)

**Before:** show that the CVAE upscales **fruit** images (Fruits-360: one fruit on a white background).

**Now:** show that **our training method and autoencoder design are not specific to fruit**: the
same pipeline, applied without changes to a new, general dataset, still learns to upscale and beats
bicubic.

- **Validation case: Stanford Cars.** Real photos with cluttered backgrounds, reflections, text
  and many viewpoints, very different from fruit on white. The car model uses the **same**
  network (encoder, prior, posterior, decoder, `z_channels: 2`), the **same** losses (hybrid L1, KL
  with free bits, LPIPS) and the **same** training recipe (cosine lr, EMA, KL warm-up) as the fruit
  ×2 runs. Only the data changes: real 192×192 photos instead of fruit crops, no white-background
  mask, and left-right flips only.
- **The evidence:** PSNR against the real 192×192 photos on the **8,041 Stanford Cars test
  images**, as gain over bicubic (dB) and the share of images where the model beats bicubic
  (`vaesr.eval.evaluate`, figure `eval_vs_bicubic.svg`).
- **Second dataset: Stanford Dogs** (animals), the same way.
- **Application: STL-10.** The real 96×96 STL-10 car and dog images are upscaled to 192×192 with the
  matching model. They have no higher-resolution original, so they are never downscaled. They are
  compared with bicubic **visually** (`vaesr.eval.upscale --native-from configs/photos/stl10_96.yaml`).

The fruit results stay in the report as the starting point the method was developed on.

## Current capabilities

| Task | Config | Status |
|---|---|---|
| ×4 CVAE, 25→100 (Fruits-360 100×100, 20 train + 4 held-out classes) | `configs/cvae_x4.yaml` | ✅ Trains end to end on Colab (midterm) |
| CNN-L1 baseline (same network, no latent) | `configs/cnn_x4.yaml` | ✅ Code ready |
| ×2 CVAE, 100→200, trained on **real 200×200** images (original-size branch) | `configs/cvae_x2_200.yaml` | 🆕 Code ready, not yet run on Colab |
| Same ×2 setup at batch 192 for GPUs with ≥ 22 GB (L4/A100) | `configs/cvae_x2_200_b192.yaml` | 🆕 Code ready |
| Same ×2 setup at batch 768 for a 96 GB RTX PRO 6000, validated against bicubic | `configs/cvae_x2_200_b768.yaml` | 🆕 Code ready |
| Same ×2 setup at batch 512 for an 80 GB A100 | `configs/cvae_x2_200_b512.yaml` | 🆕 Code ready |
| **×2 CVAE on general photos, 96→192: Stanford Cars** (validation that the method generalises) | `configs/photos/cvae_cars_x2_192.yaml` | 🆕 Data + training run on Colab (first run 2026-12-03); results pending |
| ×2 CVAE on general photos, 96→192: Stanford Dogs | `configs/photos/cvae_dogs_x2_192.yaml` | 🆕 Code ready |
| Upscale real STL-10 96×96 car / dog images → 192×192 (inputs only) | `configs/photos/stl10_96.yaml` + `vaesr.eval.upscale` | 🆕 Code ready; notebook cell 10 (each model gets its own class: cars → STL-10 cars) |
| Fine-tune a photo model from a fruit checkpoint | `--set train.init_from=<fruit run>` | 🆕 Optional |
| Upscale your own images, or real 100×100 dataset images → 200×200 | `vaesr.eval.upscale` | ✅ |
| Metrics: PSNR (full + fruit-masked; whole image for photos), gain over bicubic, sample diversity | `vaesr.eval.evaluate` | ✅ |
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

# general photos (96 -> 192): Stanford Cars, then the real STL-10 images as inputs
python -m vaesr.data.prepare  --config configs/photos/cvae_cars_x2_192.yaml
python -m vaesr.train         --config configs/photos/cvae_cars_x2_192.yaml   # needs: pip install lpips
python -m vaesr.eval.evaluate --config configs/photos/cvae_cars_x2_192.yaml
python -m vaesr.eval.upscale  --config configs/photos/cvae_cars_x2_192.yaml \
    --native-from configs/photos/stl10_96.yaml --demo-split test --demo-images 8
```

The photo configs size training in epochs (`train.epochs`), which overrides `train.steps`. For a
short test run, also pass `train.epochs=null train.num_evals=null loss.kl_warmup_frac=null`, as
notebook cell 5 does.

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
│   ├── cvae_x2_200_b192.yaml    # same, batch 192 for ≥ 22 GB GPUs
│   ├── cvae_x2_200_b512.yaml    # same, batch 512 for an 80 GB A100
│   ├── cvae_x2_200_b768.yaml    # same, batch 768 for 96 GB GPUs + val vs bicubic
│   └── photos/                  # general photos, 96→192 (the generalisation experiment)
│       ├── base_photos.yaml     # shared: same model/losses/recipe as fruit ×2, no mask, hflip, 80 epochs
│       ├── cvae_cars_x2_192.yaml  # Stanford Cars (validation dataset)
│       ├── cvae_dogs_x2_192.yaml  # Stanford Dogs
│       └── stl10_96.yaml        # STL-10 car + dog test images at 96×96: model inputs only
└── vaesr/                       # the Python package (all entry points are `python -m vaesr...`)
    ├── config.py                # YAML loading, `base:` inheritance, --set overrides
    ├── paths.py                 # data/output locations: Colab (VM disk + Drive) vs local; env overrides
    ├── losses.py                # masked L1, KL with β warm-up, optional LPIPS
    ├── train.py                 # ENTRY: resumable training → runs/<name>/
    ├── data/
    │   ├── download.py          # Fruits-360: pinned sparse checkout of only the configured classes
    │   ├── hf.py                # photos: pinned Hugging Face parquet (Cars, Dogs, STL-10), centred square crop
    │   ├── prepare.py           # ENTRY: splits → one uint8 tensor file (+ Drive cache); data.source git | hf
    │   ├── degrade.py           # THE one downsample/bicubic/mask op, used everywhere (mask off for photos)
    │   └── dataset.py           # GPU batches (lr, hr, mask, label); flips+rotations, or hflip for photos
    ├── models/
    │   └── cvae.py              # CVAE: LR encoder, prior, posterior, decoder (+ global bicubic residual)
    └── eval/
        ├── metrics.py           # PSNR (full + masked), pairwise diversity
        ├── evaluate.py          # ENTRY: metrics.json + eval_test/heldout.png + eval_vs_bicubic.svg
        ├── plots.py             # model-vs-bicubic comparison figure (config: eval.plot)
        └── upscale.py           # ENTRY: super-resolve any images / demo figures
```

The empty `baselines/`, `data/`, `eval/`, `models/` and `notebooks/` folders at the root are placeholders for Week 2–3 work, such as the SwinIR baseline and the report figures. `project_plan.md` is the full spec. It is git-ignored and kept locally.

**Where things go at runtime (Colab):**

```
/content/datasets/                    # VM disk, rebuilt each session (fast)
├── fruits-360-100x100/               # raw images (sparse checkout)
├── stanford_cars/, stanford_dogs/, stl10/   # raw parquet files (Hugging Face)
└── prepared/<prepared_name>.pt       # all splits in one tensor file

MyDrive/EE344/                        # persistent
├── cache/<prepared_name>.pt          # Drive copy of the prepared file → skips re-download
├── cache/photos/                     # cars192.pt, dogs192.pt, stl10_car_dog_96.pt
├── runs/photos/<name>/               # photo runs (same contents as below)
└── runs/<name>/
    ├── config.yaml, log.jsonl, ckpt_last.pt
    ├── samples/step_*.png            # sample grid every eval_every steps
    ├── metrics.json                  # only if eval.metrics: true
    ├── eval_test.png, eval_heldout.png
    ├── eval_vs_bicubic.svg / .png    # model vs bicubic figure, whenever metrics are computed
    └── upscaled/, upscaled_native/   # from vaesr.eval.upscale
```

Locally, the same paths fall under `<repo>/datasets` and `<repo>/outputs`. Set `VAESR_DATA`, `VAESR_OUT` or `VAESR_CACHE` to override them.

## Changelog

**2026-12-03: Goal change, general photos (uncommitted)**
- **New report goal:** show that the training method and CVAE design carry over to general
  datasets. **Stanford Cars** is the validation dataset, **Stanford Dogs** the second. Both are 96→192
  with real 192×192 ground truth. The real 96×96 **STL-10** images are upscaled as the application
  (see "Report goal" above).
- `vaesr/data/hf.py` (new) loads photo datasets from the Hugging Face Hub, each pinned to a commit:
  `tanganke/stanford_cars`, `amaye15/stanford-dogs` and `tanganke/stl10`. Only the train/test
  parquet files are downloaded. Each photo is cut to its largest centred square and resized to
  `hr_size`. Photos smaller than `min_side` are skipped, so a target is never an enlarged image.
  `data.hf.label_ids` keeps chosen classes, e.g. STL-10 car + dog. Selected with `data.source: hf`.
  The fruit (`git`) path and its caches are unchanged.
- Photo settings:
  - `data.fg_threshold: null` turns the white-background mask off (whole-image loss and PSNR).
  - `data.augment: hflip` flips left-right only, with no rotations.
  - Datasets without a `heldout` split work in training, evaluation and the demo.
- `train.init_from: <run>` starts a new run from another run's weights (fine-tuning, e.g. from a
  fruit ×2 checkpoint).
- `upscale.py`:
  - Photo models take their 96×96 input as it is, with no degradation step.
  - `--native-from configs/photos/stl10_96.yaml` upscales the real STL-10 images, several per class.
  - `--latest` also finds runs in `runs/photos/`.
- Run and cache names may contain a folder: `photos/...` → `runs/photos/`, `cache/photos/`.
- `configs/cvae_x2_200_b512.yaml` (80 GB A100) and `configs/photos/` (4 files).
- Notebook:
  - Cell 4 lists the photo configs.
  - Cell 5's smoke test switches off `epochs` / `num_evals` / `kl_warmup_frac`, which otherwise
    turned it into a full run.
  - Cell 9 shows the figure the evaluation just wrote, also for `runs/photos/` runs, and never an
    older one.
  - Cell 10 follows `CONFIG` (or its own `MODEL_CONFIG`). A photo config, including
    `base_photos.yaml`, upscales the real STL-10 images of the model's own class, 96 → 192. The
    last figure column is the original input with its own pixels, drawn at its true size (a
    quarter of the area of the outputs), not enlarged to the output size.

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
- Focus is currently on **image generation**. Validation and benchmark metrics are off unless someone asks for them, except in `cvae_x2_200_b768.yaml` (fast 96 GB GPU), which validates against bicubic during training and writes `metrics.json`.
- `evaluate.py` adds `gain_fg_mean_vs_bicubic` (dB) and `beats_bicubic_fg` (fraction of images) and prints a one-line model-vs-bicubic summary per split. Notebook cell 7 plots the val gain over bicubic.
- Evaluation also draws the model-vs-bicubic comparison as `eval_vs_bicubic.svg` / `.png` (new `vaesr/eval/plots.py`). The left panel shows mean fruit PSNR per split, bicubic → model, with the gain in dB. The right panels show per-image gain histograms (blue = model better, red = bicubic better). Set the formats with `eval.plot` in `base.yaml`; `false` turns the figure off. The full metrics JSON is no longer printed to the console; it is still saved to `metrics.json`.
- Optional training improvements, all off unless set in a config. Losses: `loss.prior_l1` (a hybrid loss that also trains the "model mean" output, z = μ_p) and `loss.free_bits` (a minimum KL per latent channel, against collapse). `train.py`: `train.lr_schedule: cosine` with `warmup_frac` / `min_lr_frac`, `train.ema` (EMA weights, used for samples, evaluation and the checkpoint's `model`), plus `train.epochs`, `train.num_evals` and `loss.kl_warmup_frac`, which set the schedule independent of batch size. See the docstrings of `vaesr/train.py` and `vaesr/losses.py`.
- Evaluation is configured in the config's `eval:` section (`splits`, `limit`, `batch_size`, `grids`, `plot`), with `--set` for one-off changes. The `--splits`, `--limit`, `--batch-size` and `--no-grids` flags are gone; `--latest` stays. Notebook cell 9 is back to one line, `!python -m vaesr.eval.evaluate --config {CONFIG}`, and cell 7 shows the figure.

**2026-11-14: Midterm report (`ce7d999`)**
- Added `vaesr/eval/upscale.py` (super-resolve arbitrary images) and expanded the Colab notebook.

**2026-11-12: Initial commit (`7f4807e`)**
- ×4 CVAE and CNN-L1 baseline, pinned sparse dataset download, on-the-fly bicubic degradation, masked L1 + KL loss, PSNR/diversity evaluation.
