"""Standalone evaluation of a trained run against bicubic: metrics.json + comparison figures.

Its own process, separate from training: it loads the run's ckpt_last.pt from Drive, so it works
in any later session (cells 1-3 + this) and frees its GPU memory when it exits. The run's saved
config.yaml decides the model and dataset; the dataset is prepared first if this session has
not done it yet (fast: restored from the Drive cache).

    python -m vaesr.eval.evaluate --config configs/cvae_x4.yaml
    python -m vaesr.eval.evaluate --config configs/cvae_x2_200_b768.yaml   # 100x100 -> 200x200
    python -m vaesr.eval.evaluate --config configs/cvae_x2_200.yaml --latest 100
    python -m vaesr.eval.evaluate --config configs/cvae_x2_200.yaml --set name=cvae_x2_200_b192
    python -m vaesr.eval.evaluate --config configs/cvae_x4.yaml --set "eval.splits=[val,test,heldout]" eval.limit=256

What to evaluate comes from the config's eval section (base.yaml), overridable with --set:
    eval.splits      any of val / test / heldout       (default [test, heldout])
    eval.limit       at most N images per split        (default null = all)
    eval.batch_size  images per forward pass           (default 128)
    eval.grids       also save eval_<split>.png        (default true)
    eval.plot        formats of eval_vs_bicubic.*      (default [svg, png]; false = none)
The same settings apply to the evaluation at the end of vaesr.train.
--latest N  the newest run whose model takes N x N inputs (e.g. 100), whatever --config names

Writes to the run's folder: metrics.json (latest result per split; splits evaluated at the same
checkpoint step are merged), eval_history.jsonl (one line per evaluation, never overwritten),
eval_<split>.png, and the comparison figure eval_vs_bicubic.svg / .png (vaesr.eval.plots).
Always computes metrics (whatever eval.metrics says), against bicubic:
    psnr_fg_bicubic / psnr_fg_mean   PSNR on the fruit only (white background excluded)
    gain_fg_mean_vs_bicubic          psnr_fg_mean - psnr_fg_bicubic, averaged per image (dB)
    beats_bicubic_fg                 fraction of images where the model mean beats bicubic
A model that learned something has gain > 0 and beats_bicubic_fg well above 0.5, on test
(trained classes) and ideally also on heldout (unseen classes).
Photo datasets (data.fg_threshold: null) have no background to leave out: the "fg" values are
then whole-image values (same keys, so the notebook and figures work unchanged), and a split the
dataset does not have (heldout) is skipped with a note.

Figure columns: LR (nearest-upscaled) | bicubic | model mean (z = mu_p) | K prior samples | HR.
"""
import datetime
import json

import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from vaesr.config import cli
from vaesr.data.dataset import Split, load_prepared
from vaesr.data.degrade import downsample, upsample_bicubic
from vaesr.eval.metrics import pairwise_diversity, psnr
from vaesr.eval.plots import plot_vs_bicubic
from vaesr.paths import prepared_file, run_dir


def eval_labels(model, label):
    """Class labels for a class-conditioned model; unseen (held-out) classes -> 'unknown' token."""
    if not model.class_cond:
        return None
    unknown = torch.full_like(label, model.num_classes)
    return torch.where(label < model.num_classes, label, unknown)


@torch.no_grad()
def evaluate_split(model, split: Split, cfg, batch_size=128, limit=None, return_gains=False):
    """Average metrics over a split. Held-out classes use the 'unknown' class token.

    return_gains=True also returns the per-image gain over bicubic on the fruit (numpy, dB),
    for the comparison figure: (metrics, gains)."""
    model.eval()
    scale, k = cfg["data"]["scale"], cfg["eval"]["num_samples"]
    sums, n, gains = {}, 0, []
    for b in split.iterate(batch_size, limit):
        label = eval_labels(model, b["label"])
        bic = upsample_bicubic(b["lr"], scale)
        mean = model.sample(b["lr"], label, temperature=0.0)
        fg_bic, fg_mean = psnr(bic, b["hr"], b["mask"]), psnr(mean, b["hr"], b["mask"])
        rows = {
            "psnr_bicubic": psnr(bic, b["hr"]),
            "psnr_fg_bicubic": fg_bic,
            "psnr_mean": psnr(mean, b["hr"]),
            "psnr_fg_mean": fg_mean,
            # Model vs bicubic on the fruit, per image: > 0 dB / > 0.5 means the model is better.
            "gain_fg_mean_vs_bicubic": fg_mean - fg_bic,
            "beats_bicubic_fg": (fg_mean > fg_bic).float(),   # fraction of images
            "lr_consistency_mean": psnr(downsample(mean, scale), b["lr"]),
        }
        if model.use_latent:
            samples = [model.sample(b["lr"], label) for _ in range(k)]
            rows["psnr_sample"] = torch.stack([psnr(s, b["hr"]) for s in samples]).mean(0)
            rows["psnr_post"] = psnr(model.reconstruct(b["lr"], b["hr"], label), b["hr"])
            rows["diversity_fg_l1"] = pairwise_diversity(samples, b["mask"])
        for key, v in rows.items():
            sums[key] = sums.get(key, 0.0) + v.sum().item()
        gains.append(rows["gain_fg_mean_vs_bicubic"].float().cpu())
        n += len(b["hr"])
    metrics = {key: round(v / n, 4) for key, v in sums.items()} | {"n_images": n}
    return (metrics, torch.cat(gains).numpy()) if return_gains else metrics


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


SPLITS = ("val", "test", "heldout")


def region(cfg):
    """Which pixels the "fg" metrics cover, for printed text and figure labels."""
    return "the whole image" if cfg["data"].get("fg_threshold", 0.94) is None else "the fruit"


def summary_line(name, r, where="the fruit"):
    """One line: model vs bicubic on the fruit (or the whole image) for one split."""
    return (f"{name:>7}: model mean {r['psnr_fg_mean']:.2f} dB vs bicubic "
            f"{r['psnr_fg_bicubic']:.2f} dB on {where} ({r['gain_fg_mean_vs_bicubic']:+.2f} dB), "
            f"better than bicubic on {100 * r['beats_bicubic_fg']:.0f}% of {r['n_images']} images")


def _as_list(v):
    """A YAML value that may be one item, a list, or false/null/[] (= empty)."""
    if not v:
        return []
    return [v] if isinstance(v, str) else list(v)


def eval_settings(cfg):
    """The eval section with defaults filled in, so configs and runs saved before these keys
    existed still work."""
    e = cfg["eval"]
    s = {"splits": _as_list(e.get("splits", ["test", "heldout"])),
         "limit": e.get("limit"),
         "batch_size": e.get("batch_size", 128),
         "grids": e.get("grids", True),
         "plot": _as_list(e.get("plot", ["svg", "png"]))}
    bad = [x for x in s["splits"] if x not in SPLITS]
    if bad or not s["splits"]:
        raise ValueError(f"eval.splits must be a non-empty list of {SPLITS}, got {e.get('splits')}")
    return s


def save_results(out, results):
    """metrics.json: merged with the existing file if it is for the same run and checkpoint step
    (so evaluating one more split later does not drop the others); eval_history.jsonl: appended."""
    path = out / "metrics.json"
    merged = results
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("run") == results["run"] and old.get("step") == results["step"]:
            merged = old | results
    path.write_text(json.dumps(merged, indent=2))
    with open(out / "eval_history.jsonl", "a") as f:
        f.write(json.dumps(results) + "\n")
    return merged


def run_evaluation(model, data, cfg, step, metrics=True):
    """metrics.json + eval_<split>.png + eval_vs_bicubic.* for the config's eval.splits; with
    metrics=False only eval_<split>.png. Everything else comes from cfg (see eval_settings).

    Called at the end of vaesr.train (with the config's eval.metrics), and by this module's
    standalone CLI below.
    """
    scale, thr = cfg["data"]["scale"], cfg["data"]["fg_threshold"]
    s = eval_settings(cfg)
    grids, where = s["grids"], region(cfg)
    splits = [x for x in s["splits"] if x in data]
    skipped = [x for x in s["splits"] if x not in data]
    if skipped:
        print(f"Note: the dataset has no {'/'.join(skipped)} split; evaluating "
              f"{'/'.join(splits) or 'nothing'}.")
    if not splits:
        return None
    out = run_dir(cfg)
    if not metrics:
        for name in splits:
            comparison_grid(model, Split(data[name], scale, thr), cfg, out / f"eval_{name}.png")
        print(f"Wrote eval_{'/'.join(splits)}.png to {out} (metrics off)")
        return None
    results = {"run": cfg["name"], "step": step,
               "evaluated_at": datetime.datetime.now().isoformat(timespec="seconds")}
    gains = {}
    for name in splits:
        split = Split(data[name], scale, thr)
        results[name], gains[name] = evaluate_split(model, split, cfg,
                                                    batch_size=s["batch_size"], limit=s["limit"],
                                                    return_gains=True)
        print(summary_line(name, results[name], where), flush=True)
        if grids:
            comparison_grid(model, split, cfg, out / f"eval_{name}.png")
    save_results(out, results)
    figures = plot_vs_bicubic(results, gains, out / "eval_vs_bicubic", s["plot"], where=where)
    print(f"Wrote {out / 'metrics.json'}, appended eval_history.jsonl"
          + (f", eval_{'/'.join(splits)}.png" if grids else "")
          + "".join(f", {p.name}" for p in figures))
    return results


def main():
    from vaesr.data.prepare import prepare
    from vaesr.eval.upscale import latest_run, load_model  # run's own config + checkpoint

    def add_args(ap):
        ap.add_argument("--latest", type=int, metavar="N",
                        help="newest run whose model takes N x N inputs (e.g. 100)")

    cfg, args = cli(__doc__, add_args)
    splits = eval_settings(cfg)["splits"]  # fail on a bad eval.splits before loading anything
    if args.latest:
        cfg = {**cfg, "name": latest_run(args.latest)}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    model, step, cfg = load_model(cfg, device)  # cfg now has the run's model + data settings
    if not prepared_file(cfg).exists():
        prepare(cfg)
    data = load_prepared(prepared_file(cfg), device)
    gpu = torch.cuda.get_device_name() if device == "cuda" else "cpu"
    print(f"Evaluating run '{cfg['name']}' at step {step} on {', '.join(splits)} "
          f"({gpu}, {cfg['data']['hr_size'] // cfg['data']['scale']} -> {cfg['data']['hr_size']} px)")
    run_evaluation(model, data, cfg, step)


if __name__ == "__main__":
    main()
