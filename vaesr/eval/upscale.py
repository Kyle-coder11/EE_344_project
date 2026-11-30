"""Super-resolve images with a trained run: LR in -> LR*scale out (25->100 for x4, 100->200 for
cvae_x2_200). No HR is ever given to the model.

    python -m vaesr.eval.upscale --config configs/cvae_x4.yaml --input my_lr_images/
    python -m vaesr.eval.upscale --config configs/cvae_x4.yaml            # demo, see below
    python -m vaesr.eval.upscale --config configs/cvae_x2_200.yaml --native-from configs/cvae_x4.yaml

The run's own saved config.yaml decides the scale and image size, so --set name=<run> works for
any run whatever --config says.

--input is one image or a folder of PNG/JPG files. An image of exactly the model's input size
(25x25 for x4, 100x100 for x2_200) goes to the model as it is. Any other image is padded to a
square with white (the dataset background), resized to the HR size and put through the training
degradation (vaesr.data.degrade.downsample), so the model gets the same kind of input it was
trained on.

Demo (no --input): saves one main-view image per class (4 classes) of the run's own dataset as
real LR-size PNG files in <out>/inputs_lr/, then upscales those files. Their HR originals go to
<out>/inputs_lr/reference_hr/ and appear as the last figure column, for comparison only: the
model never reads them. (Your own folder can have a reference_hr/ subfolder too.)

--native-from CONFIG (no --input): the demo inputs are instead the REAL images of another
prepared dataset whose image size equals the model's input size, e.g. the original 100x100
Fruits-360 images (configs/cvae_x4.yaml) for the 100->200 model. No ground truth exists above
their size, so the figure has no reference column. Run vaesr.data.prepare for that config first.
Output goes to <run dir>/upscaled_native/.

Outputs (default <run dir>/upscaled/): <name>_input<lr>.png, <name>_bicubic<hr>.png,
<name>_mean<hr>.png, <name>_sample<i>_<hr>.png, and the figure with labelled columns as
upscaled.png (300 dpi by default, --dpi).

--layout best: the figure has 4 columns, bicubic | model mean | best of the --samples
samples (also saved as <name>_best<hr>.png) | the LR input itself (drawn at the same size). "Best" is the sample with the highest PSNR on the
fruit (foreground) against the original when one exists (demo, or a reference_hr/ folder): the
original is used ONLY to pick among samples the model already made, never as model input.
Without an original (--native-from, or your own images), it is the sample whose downscale
matches the input best.

--latest N: use the most recently saved run whose model takes N x N inputs (e.g. 100 for the
100->200 runs), whatever name --config gives. Runs named "smoke" are skipped.
"""
import argparse
import datetime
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
from vaesr.data.degrade import downsample, foreground_mask, upsample_bicubic
from vaesr.eval.metrics import psnr
from vaesr.models import build_model
from vaesr.paths import out_root, prepared_file, run_dir

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
FIGURE_ROWS = 16  # the figure shows at most this many images; every image is still saved


def hr_size(cfg):
    return cfg["data"].get("hr_size", 100)  # runs from before hr_size existed were all 100x100


# -- model ----------------------------------------------------------------------------------
def latest_run(input_side, skip=("smoke",)):
    """Name of the run with the newest ckpt_last.pt whose model takes input_side x input_side."""
    found = []
    for ckpt in (out_root() / "runs").glob("*/ckpt_last.pt"):
        saved = ckpt.parent / "config.yaml"
        if ckpt.parent.name in skip or not saved.is_file():
            continue
        with open(saved, encoding="utf-8") as f:
            d = yaml.safe_load(f)["data"]
        if d.get("hr_size", 100) // d["scale"] == input_side:
            found.append((ckpt.stat().st_mtime, ckpt.parent.name))
    if not found:
        raise FileNotFoundError(f"No trained run in {out_root() / 'runs'} takes "
                                f"{input_side}x{input_side} inputs (smoke runs are skipped).")
    mtime, name = max(found)
    print(f"Latest run with {input_side}x{input_side} input: '{name}' "
          f"(checkpoint saved {datetime.datetime.fromtimestamp(mtime):%Y-%m-%d %H:%M})")
    return name


def load_model(cfg, device):
    """(model, step, run_cfg) from the run's last checkpoint. Does not need the dataset.

    The architecture and data settings (scale, hr_size, classes) come from the run's own saved
    config.yaml (written by vaesr.train), so e.g. name=cnn_x4 works even when cfg was loaded
    from another config. Use the returned run_cfg, not cfg, for anything size-related.
    """
    saved = run_dir(cfg) / "config.yaml"
    if saved.is_file():
        with open(saved, encoding="utf-8") as f:
            run_cfg = yaml.safe_load(f)
        # hr_size default 100 first: a run saved before hr_size existed was trained at 100x100,
        # whatever the current config says.
        cfg = {**cfg, "model": run_cfg["model"],
               "data": {**cfg["data"], "hr_size": 100, **run_cfg["data"]}}
    ckpt = torch.load(run_dir(cfg) / "ckpt_last.pt", map_location=device, weights_only=False)
    state = ckpt["model"]
    if "class_emb.weight" in state:  # class-conditioned: table has num_classes + 1 rows
        num_classes = state["class_emb.weight"].shape[0] - 1
    else:
        num_classes = len(cfg["data"]["train_classes"])
    model = build_model(cfg, num_classes).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, ckpt["step"], cfg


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


def load_inputs(files, scale, hr):
    """(names, lr) with lr of shape (N, 3, hr // scale, hr // scale)."""
    lr_size = hr // scale
    names, lrs = [], []
    for f in files:
        im = _read_rgb(f)
        if im.size == (lr_size, lr_size):
            x = _to_tensor(im)
        else:
            hr_t = _to_tensor(_pad_square(im))[None]
            hr_t = F.interpolate(hr_t, size=(hr, hr), mode="bicubic", antialias=True,
                                 align_corners=False).clamp(0, 1)
            x = downsample(hr_t, scale)[0]
            print(f"  {f.name}: {im.size[0]}x{im.size[1]} -> degraded to {lr_size}x{lr_size}")
        names.append(f.stem)
        lrs.append(x)
    return names, torch.stack(lrs)


def load_references(files, hr):
    """hr x hr originals from <folder>/reference_hr/<same file name>, if all of them exist."""
    refs = [f.parent / "reference_hr" / f.name for f in files]
    if not all(r.is_file() for r in refs):
        return None
    out = [_to_tensor(_read_rgb(r)) for r in refs]
    return torch.stack(out) if all(t.shape[-2:] == (hr, hr) for t in out) else None


def export_demo_inputs(cfg, folder, split="heldout", k=4, native=False):
    """Write one image per class, for k classes of a split of cfg's prepared dataset, as PNGs.

    native=False: the degraded LR image (the model input) + its HR original in reference_hr/.
    native=True:  the dataset image itself, at its own size, as the model input; no reference.

    Each class's FIRST image is used. Fruits-360 files sort as "<n>_100.jpg" (the main rotation)
    before "r_<n>_100.jpg" (rotated about a second axis, the fruit looks tilted), so the first image
    is always the main view: every row shows the same perspective. The folder is emptied first so
    images from an earlier demo are not upscaled again.
    """
    path = prepared_file(cfg)
    if not path.exists():  # e.g. cell 4 prepared another experiment's dataset this session
        from vaesr.data.prepare import prepare  # fast when the Drive cache has it
        prepare(cfg)
    data = load_prepared(path, "cpu")
    labels = data[split]["label"]
    classes = labels.unique(sorted=True)
    classes = classes[torch.linspace(0, len(classes) - 1, min(k, len(classes))).long()]
    idx = torch.stack([(labels == c).nonzero()[0, 0] for c in classes])
    b = Split(data[split], cfg["data"]["scale"]).batch(idx)
    folder = Path(folder)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    if not native:
        (folder / "reference_hr").mkdir()
    for i, (lr, hr, label) in enumerate(zip(b["lr"], b["hr"], b["label"])):
        name = f"{split}_{i:02d}_{data['class_names'][int(label)].replace(' ', '_')}.png"
        if native:
            save_image(hr, folder / name)
        else:
            save_image(lr, folder / name)
            save_image(hr, folder / "reference_hr" / name)
    shape = tuple((b["hr"] if native else b["lr"]).shape[-2:])
    print(f"Demo: wrote {len(idx)} {split} images of '{cfg['data']['prepared_name']}' "
          f"(1 per class, main view{', real dataset images' if native else ''}) "
          f"as {shape} PNGs to {folder}")
    return folder


# -- inference + output ---------------------------------------------------------------------
@torch.no_grad()
def upscale(model, lr, scale, num_samples=3, batch_size=64):
    """List of (file tag, column title, (N, 3, H, W) CPU tensor). Only `lr` reaches the model."""
    device = next(model.parameters()).device
    lr_side, hr_side = lr.shape[-1], lr.shape[-1] * scale
    n_samples = num_samples if model.use_latent else 0
    spec = [(f"input{lr_side}", f"model input\n{lr_side}x{lr_side} (enlarged)"),
            (f"bicubic{hr_side}", f"bicubic\n{hr_side}x{hr_side}"),
            (f"mean{hr_side}", f"model mean\n{hr_side}x{hr_side}")]
    spec += [(f"sample{i}_{hr_side}", f"model sample {i}\n{hr_side}x{hr_side}")
             for i in range(1, n_samples + 1)]
    outs = [[] for _ in spec]
    for start in range(0, len(lr), batch_size):
        x = lr[start:start + batch_size].to(device)
        res = [x, upsample_bicubic(x, scale), model.sample(x, temperature=0.0)]
        res += [model.sample(x) for _ in range(n_samples)]
        for o, t in zip(outs, res):
            o.append(t.cpu())
    return [(tag, title, torch.cat(o)) for (tag, title), o in zip(spec, outs)]


def best_of(samples, lr, scale, refs=None, fg_threshold=0.94):
    """(best (N, 3, H, W), chosen sample index per image, how it was judged).

    With refs: highest foreground PSNR against the original (it only ranks the samples; the
    model never sees it). Without: the sample whose downscale best matches the input lr.
    """
    if refs is not None:
        mask = foreground_mask(refs, fg_threshold)
        scores = torch.stack([psnr(s, refs, mask) for s in samples])
        how = "closest to original"
    else:
        scores = torch.stack([psnr(downsample(s, scale), lr) for s in samples])
        how = "most consistent with input"
    idx = scores.argmax(0)
    return torch.stack(samples)[idx, torch.arange(len(idx))], idx, how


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


def run(cfg, input=None, out=None, num_samples=3, demo_split="heldout", demo_images=4, dpi=300,
        native_from=None, layout="full", latest=None):
    """Upscale `input` (file or folder; None = demo) and return the matplotlib figure.

    native_from: path of another config (only used when input is None): demo on that dataset's
    real images, which must be exactly the model's input size.
    layout: "full" = input | bicubic | mean | samples | [original];
            "best" = bicubic | mean | best of the num_samples samples (see best_of) | input.
    latest: an input side (e.g. 100): use the newest run taking that size, not cfg["name"].

    The figure is saved as upscaled.png at `dpi` (300 = print quality: each 1.8-inch panel is
    540 px, so a 100x100 or 200x200 image is drawn with crisp nearest-neighbour blocks and stays
    sharp when the figure is scaled in a document).
    """
    if latest:
        cfg = {**cfg, "name": latest_run(latest)}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, step, cfg = load_model(cfg, device)  # cfg now describes the run (scale, hr_size)
    if layout == "best" and not model.use_latent:
        raise ValueError(f"run '{cfg['name']}' has no latent (CNN baseline): no samples to pick "
                         "the best from. Use layout='full'.")
    scale, hr = cfg["data"]["scale"], hr_size(cfg)
    if out is None:
        out = run_dir(cfg) / ("upscaled_native" if (input is None and native_from) else "upscaled")
    out = Path(out)
    if input is None:
        if native_from:
            src = load_config(native_from)
            if hr_size(src) != hr // scale:
                raise ValueError(f"--native-from {native_from} has {hr_size(src)}x{hr_size(src)} "
                                 f"images, but run '{cfg['name']}' takes {hr // scale}x"
                                 f"{hr // scale} inputs.")
            input = export_demo_inputs(src, out / "inputs_native", demo_split, demo_images,
                                       native=True)
        else:
            input = export_demo_inputs(cfg, out / "inputs_lr", demo_split, demo_images)
    files = list_images(input)
    names, lr = load_inputs(files, scale, hr)

    torch.manual_seed(cfg["seed"])  # same samples every time
    cols = upscale(model, lr, scale, num_samples)
    refs = load_references(files, hr)
    save_pngs(names, cols, out)
    if layout == "best":
        samples = [t for tag, _, t in cols if tag.startswith("sample")]
        best, idx, how = best_of(samples, lr, scale, refs, cfg["data"]["fg_threshold"])
        best_col = (f"best{hr}", f"best of {len(samples)} samples\n({how})", best)
        save_pngs(names, [best_col], out)
        print("best sample per image: " + ", ".join(f"{n}: {int(i) + 1}" for n, i in zip(names, idx)))
        side = lr.shape[-1]
        title = (f"{side}x{side} original\n(model input)" if refs is None
                 else f"{side}x{side} input\n(original downscaled)")
        input_col = (cols[0][0], title, cols[0][2])
        cols = [cols[1], cols[2], best_col, input_col]  # bicubic | mean | best | 100x100 input
    elif refs is not None:
        cols.append(("reference", f"original {hr}x{hr}\n(NOT given to model)", refs))

    side = lr.shape[-1]
    fig = figure(names, cols, f"run '{cfg['name']}' (step {step}): "
                              f"{side}x{side} in -> {side * scale}x{side * scale} out")
    fig.savefig(out / "upscaled.png", dpi=dpi, bbox_inches="tight")
    fig.saved_path = out / "upscaled.png"  # the run (and folder) may have been picked by `latest`
    print(f"Upscaled {len(names)} image(s) with run '{cfg['name']}' -> {out}  "
          f"(figure: upscaled.png at {dpi} dpi)")
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True, help="e.g. configs/cvae_x2_200.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--input", help="image or folder; omit for the demo")
    ap.add_argument("--out", help="output folder (default <run dir>/upscaled)")
    ap.add_argument("--samples", type=int, default=3, help="random CVAE samples per image")
    ap.add_argument("--demo-split", default="heldout", choices=["test", "heldout", "val"])
    ap.add_argument("--demo-images", type=int, default=4,
                    help="number of classes in the demo (1 image each)")
    ap.add_argument("--native-from", metavar="CONFIG",
                    help="demo on that config's real dataset images (must be the model's input "
                         "size), e.g. configs/cvae_x4.yaml for the 100->200 model")
    ap.add_argument("--dpi", type=int, default=300, help="resolution of upscaled.png")
    ap.add_argument("--layout", default="full", choices=["full", "best"],
                    help="best = 3 columns: bicubic | mean | best sample")
    ap.add_argument("--latest", type=int, metavar="N",
                    help="use the newest run whose model takes N x N inputs (e.g. 100)")
    args = ap.parse_args()
    run(load_config(args.config, args.set), args.input, args.out, args.samples,
        args.demo_split, args.demo_images, args.dpi, args.native_from, args.layout, args.latest)
