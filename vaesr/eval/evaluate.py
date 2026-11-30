"""Evaluate a trained run on the test and held-out splits: metrics.json + comparison figures.

    python -m vaesr.eval.evaluate --config configs/cvae_x4.yaml

Figure columns: LR (nearest-upscaled) | bicubic | model mean (z = mu_p) | K prior samples | HR.
"""
import json

import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from vaesr.config import cli
from vaesr.data.dataset import Split, load_prepared
from vaesr.data.degrade import downsample, upsample_bicubic
from vaesr.eval.metrics import pairwise_diversity, psnr
from vaesr.models import build_model
from vaesr.paths import prepared_file, run_dir


def eval_labels(model, label):
    """Class labels for a class-conditioned model; unseen (held-out) classes -> 'unknown' token."""
    if not model.class_cond:
        return None
    unknown = torch.full_like(label, model.num_classes)
    return torch.where(label < model.num_classes, label, unknown)


@torch.no_grad()
def evaluate_split(model, split: Split, cfg, batch_size=128, limit=None):
    """Average metrics over a split. Held-out classes use the 'unknown' class token."""
    model.eval()
    scale, k = cfg["data"]["scale"], cfg["eval"]["num_samples"]
    sums, n = {}, 0
    for b in split.iterate(batch_size, limit):
        label = eval_labels(model, b["label"])
        bic = upsample_bicubic(b["lr"], scale)
        mean = model.sample(b["lr"], label, temperature=0.0)
        rows = {
            "psnr_bicubic": psnr(bic, b["hr"]),
            "psnr_fg_bicubic": psnr(bic, b["hr"], b["mask"]),
            "psnr_mean": psnr(mean, b["hr"]),
            "psnr_fg_mean": psnr(mean, b["hr"], b["mask"]),
            "lr_consistency_mean": psnr(downsample(mean, scale), b["lr"]),
        }
        if model.use_latent:
            samples = [model.sample(b["lr"], label) for _ in range(k)]
            rows["psnr_sample"] = torch.stack([psnr(s, b["hr"]) for s in samples]).mean(0)
            rows["psnr_post"] = psnr(model.reconstruct(b["lr"], b["hr"], label), b["hr"])
            rows["diversity_fg_l1"] = pairwise_diversity(samples, b["mask"])
        for key, v in rows.items():
            sums[key] = sums.get(key, 0.0) + v.sum().item()
        n += len(b["hr"])
    return {key: round(v / n, 4) for key, v in sums.items()} | {"n_images": n}


@torch.no_grad()
def comparison_grid(model, split: Split, cfg, path, k_images=None):
    model.eval()
    scale = cfg["data"]["scale"]
    b = split.evenly_spaced(k_images or cfg["eval"]["grid_images"])
    label = eval_labels(model, b["label"])
    cols = [F.interpolate(b["lr"], scale_factor=scale, mode="nearest"),
            upsample_bicubic(b["lr"], scale),
            model.sample(b["lr"], label, temperature=0.0)]
    if model.use_latent:
        cols += [model.sample(b["lr"], label) for _ in range(min(3, cfg["eval"]["num_samples"]))]
    cols.append(b["hr"])
    grid = torch.stack(cols, dim=1).flatten(0, 1)        # row = image, column = method
    path.parent.mkdir(parents=True, exist_ok=True)
    save_image(grid, path, nrow=len(cols), padding=2, pad_value=1.0)


def load_run(cfg, device):
    data = load_prepared(prepared_file(cfg), device)
    model = build_model(cfg, data["num_train_classes"]).to(device)
    ckpt = torch.load(run_dir(cfg) / "ckpt_last.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    return model, data, ckpt["step"]


def run_evaluation(model, data, cfg, step, metrics=True):
    """metrics.json + eval_test.png / eval_heldout.png; with metrics=False only the two figures."""
    scale, thr = cfg["data"]["scale"], cfg["data"]["fg_threshold"]
    out = run_dir(cfg)
    if not metrics:
        for name in ("test", "heldout"):
            comparison_grid(model, Split(data[name], scale, thr), cfg, out / f"eval_{name}.png")
        print(f"Wrote {out / 'eval_test.png'} and eval_heldout.png (metrics off)")
        return None
    results = {"run": cfg["name"], "step": step}
    for name in ("test", "heldout"):
        split = Split(data[name], scale, thr)
        results[name] = evaluate_split(model, split, cfg)
        comparison_grid(model, split, cfg, out / f"eval_{name}.png")
    with open(out / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    print(f"Wrote {out / 'metrics.json'} and eval_test.png / eval_heldout.png")
    return results


if __name__ == "__main__":
    cfg, _ = cli(__doc__)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, data, step = load_run(cfg, device)
    run_evaluation(model, data, cfg, step)
