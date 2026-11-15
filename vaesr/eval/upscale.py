"""Super-resolve your own images with a trained run: 25x25 in -> 100x100 out. No HR is used.

    python -m vaesr.eval.upscale --config configs/cvae_x4.yaml --input my_lr_images/
    python -m vaesr.eval.upscale --config configs/cvae_x4.yaml            # demo, see below

--input is one image or a folder of PNG/JPG files. A 25x25 image goes to the model exactly as it is.
Any other image is padded to a square with white (the dataset background), resized to 100x100 and
put through the training degradation (vaesr.data.degrade.downsample), so the model gets the same
kind of 25x25 input it was trained on.

Demo (no --input): saves one main-view image per class (4 classes) as real 25x25 PNG files in
<out>/inputs_25x25/, then upscales those files. Their 100x100 originals go to
<out>/inputs_25x25/reference_hr/ and appear as the last figure column, for comparison only:
the model never reads them. (Your own folder can have a reference_hr/ subfolder too.)

Outputs (default <run dir>/upscaled/): <name>_input25.png, <name>_bicubic100.png,
<name>_mean100.png, <name>_sample<i>_100.png, and the figure with labelled columns as
upscaled.png (300 dpi by default, --dpi).
"""
import argparse
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torchvision.utils import save_image

from vaesr.config import load_config
from vaesr.data.dataset import Split, load_prepared
from vaesr.data.degrade import downsample, upsample_bicubic
from vaesr.models import build_model
from vaesr.paths import prepared_file, run_dir

HR_SIZE = 100  # Fruits-360 100x100; LR side = HR_SIZE // scale (25 for x4)
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
FIGURE_ROWS = 16  # the figure shows at most this many images; every image is still saved


# -- model ----------------------------------------------------------------------------------
def load_model(cfg, device):
    """Model from the run's last checkpoint. Does not need the dataset.

    The architecture comes from the run's own saved config.yaml (written by vaesr.train), so
    e.g. name=cnn_x4 works even when cfg was loaded from cvae_x4.yaml.
    """
    saved = run_dir(cfg) / "config.yaml"
    if saved.is_file():
        with open(saved, encoding="utf-8") as f:
            run_cfg = yaml.safe_load(f)
        cfg = {**cfg, "model": run_cfg["model"], "data": {**cfg["data"], **run_cfg["data"]}}
    ckpt = torch.load(run_dir(cfg) / "ckpt_last.pt", map_location=device, weights_only=False)
    state = ckpt["model"]
    if "class_emb.weight" in state:  # class-conditioned: table has num_classes + 1 rows
        num_classes = state["class_emb.weight"].shape[0] - 1
    else:
        num_classes = len(cfg["data"]["train_classes"])
    model = build_model(cfg, num_classes).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, ckpt["step"]


# -- inputs ---------------------------------------------------------------------------------
def list_images(path):
    p = Path(path)
    files = sorted(f for f in p.iterdir() if f.suffix.lower() in EXTS) if p.is_dir() else [p]
    if not files or not files[0].is_file():
        raise FileNotFoundError(f"No images (*{', *'.join(sorted(EXTS))}) at {p}")
    return files


def _read_rgb(path):
    """RGB on a white background (transparent pixels become white, like the dataset)."""
    im = Image.open(path).convert("RGBA")
    white = Image.new("RGBA", im.size, (255, 255, 255, 255))
    return Image.alpha_composite(white, im).convert("RGB")


def _to_tensor(im):
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255.0


def _pad_square(im):
    w, h = im.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), (255, 255, 255))
    canvas.paste(im, ((s - w) // 2, (s - h) // 2))
    return canvas


def load_inputs(files, scale):
    """(names, lr) with lr of shape (N, 3, 25, 25) for x4."""
    lr_size = HR_SIZE // scale
    names, lrs = [], []
    for f in files:
        im = _read_rgb(f)
        if im.size == (lr_size, lr_size):
            x = _to_tensor(im)
        else:
            hr = _to_tensor(_pad_square(im))[None]
            hr = F.interpolate(hr, size=(HR_SIZE, HR_SIZE), mode="bicubic", antialias=True,
                               align_corners=False).clamp(0, 1)
            x = downsample(hr, scale)[0]
            print(f"  {f.name}: {im.size[0]}x{im.size[1]} -> degraded to {lr_size}x{lr_size}")
        names.append(f.stem)
        lrs.append(x)
    return names, torch.stack(lrs)


def load_references(files):
    """100x100 originals from <folder>/reference_hr/<same file name>, if all of them exist."""
    refs = [f.parent / "reference_hr" / f.name for f in files]
    if not all(r.is_file() for r in refs):
        return None
    out = [_to_tensor(_read_rgb(r)) for r in refs]
    return torch.stack(out) if all(t.shape[-2:] == (HR_SIZE, HR_SIZE) for t in out) else None


def export_demo_inputs(cfg, folder, split="heldout", k=4):
    """Write one image per class, for k classes of a split, as 25x25 PNGs (+ 100x100 originals).

    Each class's FIRST image is used. Fruits-360 files sort as "<n>_100.jpg" (the main rotation)
    before "r_<n>_100.jpg" (rotated about a second axis, the fruit looks tilted), so the first image
    is always the main view: every row shows the same perspective. The folder is emptied first so
    images from an earlier demo are not upscaled again.
    """
    data = load_prepared(prepared_file(cfg), "cpu")
    labels = data[split]["label"]
    classes = labels.unique(sorted=True)
    classes = classes[torch.linspace(0, len(classes) - 1, min(k, len(classes))).long()]
    idx = torch.stack([(labels == c).nonzero()[0, 0] for c in classes])
    b = Split(data[split], cfg["data"]["scale"]).batch(idx)
    folder = Path(folder)
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "reference_hr").mkdir(parents=True)
    for i, (lr, hr, label) in enumerate(zip(b["lr"], b["hr"], b["label"])):
        name = f"{split}_{i:02d}_{data['class_names'][int(label)].replace(' ', '_')}.png"
        save_image(lr, folder / name)
        save_image(hr, folder / "reference_hr" / name)
    print(f"Demo: wrote {len(idx)} {split} images (1 per class, main view) as "
          f"{tuple(b['lr'].shape[-2:])} PNGs to {folder}")
    return folder


# -- inference + output ---------------------------------------------------------------------
@torch.no_grad()
def upscale(model, lr, scale, num_samples=3, batch_size=64):
    """List of (file tag, column title, (N, 3, H, W) CPU tensor). Only `lr` reaches the model."""
    device = next(model.parameters()).device
    lr_side, hr_side = lr.shape[-1], lr.shape[-1] * scale
    cols = {"input25": [], "bicubic100": [], "mean100": []}
    cols |= {f"sample{i + 1}_100": [] for i in range(num_samples if model.use_latent else 0)}
    for start in range(0, len(lr), batch_size):
        x = lr[start:start + batch_size].to(device)
        outs = [x, upsample_bicubic(x, scale), model.sample(x, temperature=0.0)]
        outs += [model.sample(x) for _ in range(len(cols) - 3)]
        for key, t in zip(cols, outs):
            cols[key].append(t.cpu())
    titles = {"input25": f"model input\n{lr_side}x{lr_side} (enlarged)",
              "bicubic100": f"bicubic\n{hr_side}x{hr_side}",
              "mean100": f"model mean\n{hr_side}x{hr_side}"}
    titles |= {k: f"model sample {k[6:-4]}\n{hr_side}x{hr_side}" for k in cols if k.startswith("sample")}
    return [(k, titles[k], torch.cat(v)) for k, v in cols.items()]


def save_pngs(names, cols, out):
    out.mkdir(parents=True, exist_ok=True)
    for tag, _, t in cols:
        for name, img in zip(names, t):
            save_image(img, out / f"{name}_{tag}.png")


def figure(names, cols, title=""):
    n, m = min(len(names), FIGURE_ROWS), len(cols)
    fig, axes = plt.subplots(n, m, figsize=(1.8 * m, 1.8 * n + 0.6), squeeze=False)
    for j, (_, col_title, t) in enumerate(cols):
        for i in range(n):
            ax = axes[i][j]
            ax.imshow(t[i].permute(1, 2, 0).numpy(), interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0:
                ax.set_title(col_title, fontsize=9)
            if j == 0:
                ax.set_ylabel(names[i], fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def run(cfg, input=None, out=None, num_samples=3, demo_split="heldout", demo_images=4, dpi=300):
    """Upscale `input` (file or folder; None = demo) and return the matplotlib figure.

    The figure is saved as upscaled.png at `dpi` (300 = print quality: each 1.8-inch panel is
    540 px, i.e. a 100x100 image is drawn with ~5x5 px blocks by nearest-neighbour, so it stays
    sharp when the figure is scaled in a document).
    """
    out = Path(out) if out else run_dir(cfg) / "upscaled"
    if input is None:
        input = export_demo_inputs(cfg, out / "inputs_25x25", demo_split, demo_images)
    files = list_images(input)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, step = load_model(cfg, device)
    scale = cfg["data"]["scale"]
    names, lr = load_inputs(files, scale)

    torch.manual_seed(cfg["seed"])  # same samples every time
    cols = upscale(model, lr, scale, num_samples)
    refs = load_references(files)
    save_pngs(names, cols, out)
    if refs is not None:
        cols.append(("reference", f"original {HR_SIZE}x{HR_SIZE}\n(NOT given to model)", refs))

    fig = figure(names, cols, f"run '{cfg['name']}' (step {step}): "
                              f"{lr.shape[-1]}x{lr.shape[-1]} in -> {lr.shape[-1] * scale}x"
                              f"{lr.shape[-1] * scale} out")
    fig.savefig(out / "upscaled.png", dpi=dpi, bbox_inches="tight")
    print(f"Upscaled {len(names)} image(s) with run '{cfg['name']}' -> {out}  "
          f"(figure: upscaled.png at {dpi} dpi)")
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True, help="e.g. configs/cvae_x4.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--input", help="image or folder; omit for the demo")
    ap.add_argument("--out", help="output folder (default <run dir>/upscaled)")
    ap.add_argument("--samples", type=int, default=3, help="random CVAE samples per image")
    ap.add_argument("--demo-split", default="heldout", choices=["test", "heldout", "val"])
    ap.add_argument("--demo-images", type=int, default=4,
                    help="number of classes in the demo (1 image each)")
    ap.add_argument("--dpi", type=int, default=300, help="resolution of upscaled.png")
    args = ap.parse_args()
    run(load_config(args.config, args.set), args.input, args.out, args.samples,
        args.demo_split, args.demo_images, args.dpi)
