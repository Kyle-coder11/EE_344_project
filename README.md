# CVAE Super-Resolution: from Fruits-360 to General Photos

**EE 344 final project.** Yancheng (Ryan) Chen (ryanch77) · Bryan Zhang (bryan747) · Franklin Fu (zhenyf) · Yi Wang (yiw25)

Code: the `vaesr/` package · Experiments: [`colab.ipynb`](colab.ipynb) · How to run it: [Repository guide](#repository-guide), below the report.

## 1. Introduction

Super-resolution is ill-posed: one low-resolution (LR) image fits many high-resolution (HR) images.
A network trained only to minimise pixel error predicts the average of those answers, so its output
is blurry. A **conditional VAE (CVAE)** handles this differently. It learns a latent variable `z`
conditioned on the LR image. Each sample of `z` decodes to one plausible HR image, so one input
gives several different outputs. Our design follows VarSR [2], which applies the VAE [1] to
super-resolution.

We developed the method on **Fruits-360** (×4, 25→100 px). We then tested whether it is specific to
fruit. The same network, losses and training recipe were trained on **Stanford Cars** (×2, 96→192 px),
and the result was applied to real 96×96 **STL-10** photos.

**Changes from the proposal.** We use a CVAE instead of a plain VAE, because super-resolution needs
the latent conditioned on the LR input. The diffusion-model comparison was dropped: it would mean
training a second model from scratch, not extending this one. The final target moved from
fruit 100→200 to general photos, because photos test generalisation and have real ground truth at 192×192.

## 2. Method

- **Model.** An LR encoder feeds a Gaussian prior p(z | LR) over a spatial latent. A posterior
  q(z | LR, HR) is used only in training. The decoder (residual blocks [4], pixel-shuffle
  upsampling [3]) predicts the detail to add to the bicubic upscale. At test time `z` is either the
  prior mean (**"mean output"**) or a random draw from the prior (**"sample"**).
- **Loss.** L1 reconstruction + β·KL(q ‖ p), with β warmed up from 0 to avoid posterior collapse.
  The photo runs also use an L1 term on the mean output, a free-bits floor on the KL, and an LPIPS
  term [5] (weight 0.1).
- **Data.** Each LR input is made by antialiased bicubic downsampling of the HR image, so the exact
  ground truth is known. The same function is used in training and evaluation.
  - *Fruits-360* [6]: 24 classes. 20 for training (10,028 train / 530 val / 3,537 test) and
    4 held out entirely (Peach, Lychee, Corn, Cantaloupe; 644 images).
  - *Stanford Cars* [7]: each photo is cropped to its centred square and resized to 192×192. Photos
    smaller than 192 px are skipped, leaving 7,093 train / 380 val / 7,402 test.
  - *STL-10* [8]: 1,600 real 96×96 car and dog test images. They have no higher-resolution
    original, so they are used as inputs only.
- **Training.** AdamW. Fruit: batch 32, lr 2×10⁻⁴, 20,000 steps on a Colab T4 (about 12 min).
  Cars: batch 512, lr 8×10⁻⁴ with a cosine schedule and EMA weights, 80 epochs (1,108 steps) on an A100.
- **Metrics.** PSNR = 10·log₁₀(1 / MSE) in decibels, for pixels in [0, 1]. Fruits-360 uses fruit
  pixels only; photos use the whole image. We report each method's **gain over bicubic** (its PSNR
  minus bicubic's on the same images). Bicubic's own PSNR differs between image sets, so gains
  compare across sets better than raw PSNR does. Each +3 dB roughly halves the mean squared error,
  so a gain of *g* dB means 10^(*g*/10) times lower error than bicubic. We also report sample
  diversity (mean pairwise L1 between samples). PSNR with the posterior `z` is a diagnostic only,
  because it uses the HR image.

## 3. Results

### 3.1 Fruits-360, ×4 (25→100)

| Method | Test PSNR (dB) | Test gain over bicubic (dB) | Held-out PSNR (dB) | Held-out gain over bicubic (dB) |
|---|---|---|---|---|
| Bicubic | 23.86 | — | 25.34 | — |
| CNN-L1 baseline (same network, no latent) | 30.22 | **+6.35** | 30.00 | +4.66 |
| CVAE, mean output | 29.88 | +6.02 | 30.03 | **+4.69** |
| CVAE, random sample | 27.96 | +4.09 | 28.83 | +3.49 |
| CVAE, posterior `z` (diagnostic) | 37.18 | +13.32 | 35.97 | +10.63 |

On test fruit, the CVAE mean gains 6.0 dB over bicubic, which is 4× lower squared error. On unseen
fruit it gains 4.7 dB, about 3× lower. The CVAE mean and the CNN are within 0.34 dB of each other.
Samples score 1.2–1.9 dB lower, but they show more texture (Figure 1). PSNR rewards the smooth
average, not one sharp guess.

![Fruits-360 held-out results](report/figures/fruit_heldout.png)

*Figure 1. Held-out fruit, never seen in training. Columns: 25×25 input, bicubic, CVAE mean,
three CVAE samples, original 100×100. Peach and lychee gain plausible texture. Corn kernels and
the cantaloupe's net pattern are not recovered.*

### 3.2 Generalisation: Stanford Cars, ×2 (96→192)

The model, losses and recipe are those of the fruit ×2 runs. Only the data changed.

| Method (7,402 test images) | PSNR (dB) | Gain over bicubic (dB) |
|---|---|---|
| Bicubic | 27.55 | — |
| CVAE, mean output | 30.99 | **+3.44** |
| CVAE, random sample | 29.19 | +1.64 |
| CVAE, posterior `z` (diagnostic) | 36.47 | +8.92 |

The mean output's +3.44 dB is about 2.2× lower squared error than bicubic. It beats bicubic on
**100% of the 7,402 test images**. Sample diversity is 0.015.
The validation gain rises steadily during training and has not fully levelled off at the end (Figure 2).

![Cars: model vs bicubic](report/figures/cars_vs_bicubic.svg)

*Figure 2a. Stanford Cars test set: mean PSNR of bicubic and the CVAE mean output, and the
per-image gain over bicubic.*

![Cars: training curves](report/figures/cars_training_curves.png)

*Figure 2b. Training on Stanford Cars: L1 loss, KL per latent element (it stays well above 0, so no
collapse), validation PSNR, and validation gain over bicubic (whole image).*

![Cars: test examples](report/figures/cars_eval_test.jpg)

*Figure 3. Stanford Cars test images. Columns: 96×96 input, bicubic, CVAE mean, three CVAE
samples, original 192×192.*

### 3.3 Application: real 96×96 STL-10 photos

We upscaled real STL-10 images to 192×192 with the Cars model (Figure 4). These have no
ground truth, so the comparison with bicubic is visual only. Wheels, edges and lettering come out
sharper than bicubic. The model was trained only on cars, but it also sharpens the dog images.

![STL-10 upscaled](report/figures/stl10_upscaled.jpg)

*Figure 4. Real STL-10 images, 96→192. Columns: bicubic, CVAE mean, best of 8 samples (the one
most consistent with the input after downsampling), and the 96×96 input at its true size.*

## 4. Discussion and limitations

- **PSNR favours the mean.** On both datasets, samples trade 1.2–1.9 dB of PSNR for texture. Showing
  that samples are *better* needs perceptual metrics (SSIM, LPIPS), which we have not reported.
- **The latent carries real detail.** Posterior `z` beats the prior mean by 5.9–7.3 dB on fruit and
  5.5 dB on cars. The HR detail is in `z`, but the prior cannot predict all of it from the LR image.
  A more expressive prior is the clearest next step.
- **What did not carry over.** Fine repeating texture (corn kernels, cantaloupe netting) on
  unseen fruit is not recovered.
- **Limitations.** The Cars results are compared only against bicubic, not a CNN baseline.
  Training uses synthetic bicubic degradation, and real low-resolution photos differ. Compute
  (Colab GPUs) limited how many runs and tuning sweeps we could do.

## 5. Conclusion

A VarSR-style CVAE beat bicubic by 6.0 dB at ×4 on fruit (4× lower squared error). Without any
change to the network, losses or recipe, it also beat bicubic on every Stanford Cars test image at
×2: +3.44 dB, or 2.2× lower squared error. So the design is not
specific to fruit. Its random samples add texture that PSNR does not reward.

## References

1. D. P. Kingma and M. Welling, "Auto-Encoding Variational Bayes," ICLR, 2014. arXiv:1312.6114.
2. S. Hyun and J.-P. Heo, "VarSR: Variational Super-Resolution Network for Very Low Resolution Images," ECCV, 2020.
3. W. Shi et al., "Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network," CVPR, 2016.
4. B. Lim et al., "Enhanced Deep Residual Networks for Single Image Super-Resolution," CVPR Workshops, 2017.
5. R. Zhang et al., "The Unreasonable Effectiveness of Deep Features as a Perceptual Metric," CVPR, 2018.
6. H. Mureșan and M. Oltean, "Fruit recognition from images using deep learning," Acta Univ. Sapientiae, Informatica, 2018.
7. J. Krause et al., "3D Object Representations for Fine-Grained Categorization," ICCV Workshops, 2013.
8. A. Coates, A. Ng and H. Lee, "An Analysis of Single-Layer Networks in Unsupervised Feature Learning," AISTATS, 2011.

---

# Repository guide

A conditional VAE (VarSR-style) for super-resolution. It encodes the low-res image, samples a
spatial latent `z`, and decodes the high-res detail. Because `z` can be resampled, one input gives
**several plausible outputs**, which a normal CNN upscaler can't do.

## Current capabilities

| Task | Config | Status |
|---|---|---|
| ×4 CVAE, 25→100 (Fruits-360 100×100, 20 train + 4 held-out classes) | `configs/cvae_x4.yaml` | ✅ Trains end to end on Colab (midterm) |
| CNN-L1 baseline (same network, no latent) | `configs/cnn_x4.yaml` | ✅ Code ready |
| ×2 CVAE, 100→200, trained on **real 200×200** images (original-size branch) | `configs/cvae_x2_200.yaml` | 🆕 Code ready, not yet run on Colab |
| Same ×2 setup at batch 192 for GPUs with ≥ 22 GB (L4/A100) | `configs/cvae_x2_200_b192.yaml` | 🆕 Code ready |
| Same ×2 setup at batch 768 for a 96 GB RTX PRO 6000, validated against bicubic | `configs/cvae_x2_200_b768.yaml` | 🆕 Code ready |
| Same ×2 setup at batch 512 for an 80 GB A100 | `configs/cvae_x2_200_b512.yaml` | 🆕 Code ready |
| **×2 CVAE on general photos, 96→192: Stanford Cars** (validation that the method generalises) | `configs/photos/cvae_cars_x2_192.yaml` | ✅ Trained and evaluated (2026-12-03): +3.44 dB over bicubic, see report §3.2 |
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
├── report/figures/              # figures used in the report above (copied from run outputs)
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

**2026-12-04: Final report**
- The final report is now the top of this README; its figures are in `report/figures/`.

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
