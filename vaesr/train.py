"""Train a CVAE (or the CNN-L1 baseline). Resumes automatically from the run's last checkpoint.

    python -m vaesr.train --config configs/cvae_x4.yaml
    python -m vaesr.train --config configs/cvae_x4.yaml --set train.steps=300 name=smoke
    python -m vaesr.train --config configs/cvae_x2_200.yaml      # 100x100 -> 200x200

Writes to <out_root>/runs/<name>/ (on Google Drive in Colab):
    config.yaml, log.jsonl, ckpt_last.pt, samples/step_*.png, and at the end metrics.json +
    eval_test.png / eval_heldout.png (see vaesr.eval.evaluate).
    train.val_images=0 skips the val metrics; eval.metrics=false skips metrics.json (grids only).

Optional schedule keys (all off by default, so older configs train exactly as before):
    train.epochs          passes over the train set; overrides train.steps
    train.num_evals       sample grids / checkpoints over the run; overrides train.eval_every
    loss.kl_warmup_frac   KL warm-up as a fraction of the run; overrides loss.kl_warmup
    train.lr_schedule     constant (default) | cosine (decays to min_lr_frac * lr)
    train.warmup_frac     linear lr warm-up over this fraction of the run (default 0)
    train.min_lr_frac     cosine floor as a fraction of train.lr (default 0)
    train.ema             EMA decay of the weights, e.g. 0.999; 0 = off (default)
    train.init_from       name of another run: a NEW run starts from that run's weights
                          (fine-tuning, e.g. the fruit 100->200 model on Stanford Cars). The
                          model settings must match it. Ignored once this run has a checkpoint.
The resolved step counts are written to the run's config.yaml.

Photo datasets (data.source: hf, see vaesr.data.hf): data.fg_threshold: null (no background to
leave out: whole-image loss and PSNR) and data.augment: hflip (no upside-down cars).

With train.ema > 0, samples, val metrics, the final evaluation and the checkpoint's "model"
weights (what vaesr.eval.evaluate / upscale load) are the EMA weights; the raw training weights
are kept as "model_raw" for resuming.

Reading log.jsonl (plan section 4.2):
    kl ~ 0                   -> posterior collapse (decoder ignores z, diversity ~ 0)
    val psnr_post >> psnr_mean -> z leaks HR detail the prior cannot produce: raise beta_max
    l1_prior >> l1           -> the "model mean" output is much worse than posterior samples
"""
import copy
import json
import math
import os
import time

import torch
import yaml

from vaesr.config import cli
from vaesr.data.dataset import Split, load_prepared
from vaesr.eval.evaluate import comparison_grid, eval_settings, evaluate_split, run_evaluation
from vaesr.losses import SRLoss
from vaesr.models import build_model
from vaesr.paths import prepared_file, run_dir

LABEL_DROPOUT = 0.1  # class_cond only: fraction of labels replaced by the "unknown" token


class EMA:
    """Exponential moving average of the model weights (a smoother model for sampling and eval).

    The decay ramps up as min(decay, (1 + step) / (10 + step)), so a short run (e.g. 833 steps at
    batch 768) is not dominated by the random initial weights.
    """

    def __init__(self, model, decay):
        self.decay = decay
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self._ema = list(self.model.parameters())
        self._src = list(model.parameters())

    @torch.no_grad()
    def update(self, model, step):
        d = min(self.decay, (1 + step) / (10 + step))
        torch._foreach_lerp_(self._ema, self._src, 1 - d)   # ema += (1 - d) * (src - ema)
        for e, b in zip(self.model.buffers(), model.buffers()):
            e.copy_(b)


def resolve_schedule(cfg, n_train):
    """Turn the optional relative settings (epochs, num_evals, kl_warmup_frac) into step counts.
    Written back into cfg, so the saved config.yaml shows the values actually used."""
    t, loss = cfg["train"], cfg["loss"]
    if t.get("epochs"):
        t["steps"] = max(1, round(t["epochs"] * n_train / t["batch_size"]))
    if t.get("num_evals"):
        t["eval_every"] = max(1, t["steps"] // t["num_evals"])
    if loss.get("kl_warmup_frac") is not None:
        loss["kl_warmup"] = round(loss["kl_warmup_frac"] * t["steps"])
    return cfg


def lr_at(step, t):
    """Learning rate at `step`: linear warm-up, then constant or cosine decay. Depends on the step
    only (no scheduler state), so a resumed run continues on exactly the same curve."""
    base, total = t["lr"], t["steps"]
    warm = round(t.get("warmup_frac", 0.0) * total)
    if step < warm:
        return base * (step + 1) / warm
    if t.get("lr_schedule", "constant") != "cosine":
        return base
    floor = t.get("min_lr_frac", 0.0) * base
    progress = min(1.0, (step - warm) / max(1, total - warm))
    return floor + (base - floor) * 0.5 * (1 + math.cos(math.pi * progress))


def save_checkpoint(path, model, opt, scaler, step, ema=None):
    """"model" = the weights to use for inference (EMA if on); "model_raw" = training weights."""
    state = {"opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step}
    if ema is None:
        state["model"] = model.state_dict()
    else:
        state["model"], state["model_raw"] = ema.model.state_dict(), model.state_dict()
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)  # atomic: a disconnect mid-save never corrupts ckpt_last.pt


def amp_dtype_for(device):
    """bf16 on Ampere or newer (A100 = 8.0, L4 = 8.9); fp16 on older GPUs (T4 = 7.5), where bf16
    is only emulated and slow."""
    if device == "cuda" and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


def main():
    cfg, _ = cli(__doc__)
    t = cfg["train"]
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no GPU found. In Colab: Runtime > Change runtime type > T4 GPU.")
    # Fixed input sizes (e.g. 25x25 -> 100x100): let cuDNN pick the fastest conv kernels once.
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True  # fp32 parts (eval, sample grids) on A100 / L4
    torch.backends.cudnn.allow_tf32 = True

    data = load_prepared(prepared_file(cfg), device)
    scale, thr = cfg["data"]["scale"], cfg["data"]["fg_threshold"]
    train = Split(data["train"], scale, thr, cfg["data"].get("augment", "dihedral"))
    val = Split(data["val"], scale, thr)
    num_classes = data["num_train_classes"]
    resolve_schedule(cfg, len(train))

    out = run_dir(cfg)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    model = build_model(cfg, num_classes).to(device)
    # channels_last (NHWC) is the layout tensor-core conv kernels want for fp16/bf16; with NCHW,
    # cuDNN inserts transposes around every conv.
    mem_fmt = torch.channels_last if t.get("channels_last", True) else torch.contiguous_format
    model = model.to(memory_format=mem_fmt)
    # fused: one kernel for the whole AdamW update instead of several per parameter tensor.
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=0.0,
                            fused=device == "cuda")
    use_amp = t["amp"] and device == "cuda"
    amp_dtype = amp_dtype_for(device)
    # bf16 (A100, L4, ...) has fp32's range: no loss scaling, so no GradScaler and no per-step
    # inf check that makes the CPU wait for the GPU. fp16 (T4) still needs it.
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    loss_fn = SRLoss(cfg, device)
    prior_mean = loss_fn.needs_prior_mean and model.use_latent
    # Optional: compile the training forward (fuses the many small SiLU / add / concat kernels).
    # The first steps are slow while it compiles (~1 min). Checkpoints and eval use `model`.
    fwd = torch.compile(model) if t.get("compile", False) and device == "cuda" else model

    step, ckpt_path, ckpt = 0, out / "ckpt_last.pt", None
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt.get("model_raw", ckpt["model"]))
        opt.load_state_dict(ckpt["opt"])
        if scaler.is_enabled() and ckpt.get("scaler"):  # empty if saved by a bf16 run
            scaler.load_state_dict(ckpt["scaler"])
        step = ckpt["step"]
        print(f"Resumed from step {step} ({ckpt_path})")
    elif t.get("init_from"):
        # Fine-tuning: only the weights (the EMA ones if that run used EMA: the weights it was
        # evaluated with). Optimizer, step and schedule start fresh for this run.
        src = run_dir({"name": t["init_from"]}) / "ckpt_last.pt"
        if not src.exists():
            raise FileNotFoundError(f"train.init_from: no checkpoint at {src}")
        init = torch.load(src, map_location=device, weights_only=False)
        model.load_state_dict(init["model"])
        print(f"Initialised from run '{t['init_from']}' (its step {init['step']}): fine-tuning")
        del init
    # The lr is set from lr_at(step) before every optimizer step (not taken from the checkpoint).

    ema = EMA(model, t["ema"]) if t.get("ema", 0) > 0 else None
    if ema is not None and ckpt is not None and "model_raw" in ckpt:
        ema.model.load_state_dict(ckpt["model"])     # resume the average, not restart it
    infer = ema.model if ema is not None else model  # samples, val metrics, final evaluation
    del ckpt

    n_params = sum(p.numel() for p in model.parameters())
    gpu = torch.cuda.get_device_name() if device == "cuda" else "none"
    print(f"Run {cfg['name']}: {n_params / 1e6:.2f}M params, {len(train):,} train images, "
          f"batch={t['batch_size']}, steps={t['steps']} "
          f"(~{t['steps'] * t['batch_size'] / len(train):.0f} epochs), device={device} ({gpu}), "
          f"amp={str(amp_dtype).split('.')[-1] if use_amp else False}, "
          f"channels_last={mem_fmt is torch.channels_last}, compile={fwd is not model}, out={out}")
    print(f"  lr {t['lr']:g} {t.get('lr_schedule', 'constant')} (warm-up "
          f"{t.get('warmup_frac', 0):g}), ema={t.get('ema', 0)}, kl_warmup={cfg['loss']['kl_warmup']}, "
          f"free_bits={loss_fn.free_bits}, prior_l1={loss_fn.prior_l1}, "
          f"lpips={cfg['loss'].get('lpips', 0)}, eval_every={t['eval_every']}")

    log_f = open(out / "log.jsonl", "a")
    acc, t0, last = {}, time.time(), step
    model.train()
    while step < t["steps"]:
        batch = train.random_batch(t["batch_size"])
        label = None
        if model.class_cond:
            drop = torch.rand(len(batch["label"]), device=device) < LABEL_DROPOUT
            label = torch.where(drop, torch.full_like(batch["label"], num_classes), batch["label"])

        lr_img = batch["lr"].contiguous(memory_format=mem_fmt)
        hr_img = batch["hr"].contiguous(memory_format=mem_fmt)
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            sr, kl, sr_prior = fwd(lr_img, hr_img, label, prior_mean=prior_mean)
        loss, logs = loss_fn(sr, kl, batch, step, sr_prior)

        lr_now = lr_at(step, t)
        for g in opt.param_groups:
            g["lr"] = lr_now
        logs["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
        scaler.step(opt)
        scaler.update()
        if ema is not None:
            ema.update(model, step)
        step += 1

        for k, v in logs.items():
            acc[k] = acc.get(k, 0.0) + v               # stays on the GPU: no per-step sync
        if step % t["log_every"] == 0:
            n = step - last
            row = {"step": step, **{k: round(float(v) / n, 7 if k == "lr" else 5)
                                    for k, v in acc.items()},
                   "steps_per_s": round(n / (time.time() - t0), 2)}
            if device == "cuda":  # peak GPU memory so far: tells you how far batch_size can go
                row["mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            print("  ".join(f"{k}={v}" for k, v in row.items()), flush=True)
            log_f.write(json.dumps(row) + "\n")
            log_f.flush()
            acc, t0, last = {}, time.time(), step

        if step % t["eval_every"] == 0 or step == t["steps"]:
            if t["val_images"] > 0:
                v = evaluate_split(infer, val, cfg, limit=t["val_images"])
                print(f"[val @ {step}] " + "  ".join(f"{k}={x}" for k, x in v.items()),
                      flush=True)
                log_f.write(json.dumps({"step": step, "val": v}) + "\n")
                log_f.flush()
            comparison_grid(infer, val, cfg, out / "samples" / f"step_{step:06d}.png")
            save_checkpoint(ckpt_path, model, opt, scaler, step, ema)
            model.train()
            t0 = time.time()  # don't count eval time in steps_per_s

    log_f.close()
    metrics = cfg["eval"].get("metrics", True)
    print("Training done. Final " + ("evaluation" if metrics else "comparison grids")
          + f" on {', '.join(eval_settings(cfg)['splits'])}:")
    run_evaluation(infer, data, cfg, step, metrics=metrics)


if __name__ == "__main__":
    main()
