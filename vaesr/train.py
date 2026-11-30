"""Train a CVAE (or the CNN-L1 baseline). Resumes automatically from the run's last checkpoint.

    python -m vaesr.train --config configs/cvae_x4.yaml
    python -m vaesr.train --config configs/cvae_x4.yaml --set train.steps=300 name=smoke
    python -m vaesr.train --config configs/cvae_x2_200.yaml      # 100x100 -> 200x200

Writes to <out_root>/runs/<name>/ (on Google Drive in Colab):
    config.yaml, log.jsonl, ckpt_last.pt, samples/step_*.png, and at the end metrics.json +
    eval_test.png / eval_heldout.png (see vaesr.eval.evaluate).
    train.val_images=0 skips the val metrics; eval.metrics=false skips metrics.json (grids only).

Reading log.jsonl (plan section 4.2):
    kl ~ 0                   -> posterior collapse (decoder ignores z, diversity ~ 0)
    val psnr_post >> psnr_mean -> z leaks HR detail the prior cannot produce: raise beta_max
"""
import json
import os
import time

import torch
import yaml

from vaesr.config import cli
from vaesr.data.dataset import Split, load_prepared
from vaesr.eval.evaluate import comparison_grid, evaluate_split, run_evaluation
from vaesr.losses import SRLoss
from vaesr.models import build_model
from vaesr.paths import prepared_file, run_dir

LABEL_DROPOUT = 0.1  # class_cond only: fraction of labels replaced by the "unknown" token


def save_checkpoint(path, model, opt, scaler, step):
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                "scaler": scaler.state_dict(), "step": step}, tmp)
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

    out = run_dir(cfg)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    data = load_prepared(prepared_file(cfg), device)
    scale, thr = cfg["data"]["scale"], cfg["data"]["fg_threshold"]
    train, val = Split(data["train"], scale, thr), Split(data["val"], scale, thr)
    num_classes = data["num_train_classes"]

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
    # Optional: compile the training forward (fuses the many small SiLU / add / concat kernels).
    # The first steps are slow while it compiles (~1 min). Checkpoints and eval use `model`.
    fwd = torch.compile(model) if t.get("compile", False) and device == "cuda" else model

    step, ckpt_path = 0, out / "ckpt_last.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        if scaler.is_enabled() and ckpt.get("scaler"):  # empty if saved by a bf16 run
            scaler.load_state_dict(ckpt["scaler"])
        for g in opt.param_groups:  # the config's lr, not the one stored in the checkpoint
            g["lr"] = t["lr"]
        step = ckpt["step"]
        print(f"Resumed from step {step} ({ckpt_path})")

    n_params = sum(p.numel() for p in model.parameters())
    gpu = torch.cuda.get_device_name() if device == "cuda" else "none"
    print(f"Run {cfg['name']}: {n_params / 1e6:.2f}M params, {len(train):,} train images, "
          f"batch={t['batch_size']}, device={device} ({gpu}), "
          f"amp={str(amp_dtype).split('.')[-1] if use_amp else False}, "
          f"channels_last={mem_fmt is torch.channels_last}, compile={fwd is not model}, out={out}")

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
            sr, kl = fwd(lr_img, hr_img, label)
        loss, logs = loss_fn(sr, kl, batch, step)

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
        scaler.step(opt)
        scaler.update()
        step += 1

        for k, v in logs.items():
            acc[k] = acc.get(k, 0.0) + v               # stays on the GPU: no per-step sync
        if step % t["log_every"] == 0:
            n = step - last
            row = {"step": step, **{k: round(float(v) / n, 5) for k, v in acc.items()},
                   "steps_per_s": round(n / (time.time() - t0), 2)}
            if device == "cuda":  # peak GPU memory so far: tells you how far batch_size can go
                row["mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            print("  ".join(f"{k}={v}" for k, v in row.items()), flush=True)
            log_f.write(json.dumps(row) + "\n")
            log_f.flush()
            acc, t0, last = {}, time.time(), step

        if step % t["eval_every"] == 0 or step == t["steps"]:
            if t["val_images"] > 0:
                v = evaluate_split(model, val, cfg, limit=t["val_images"])
                print(f"[val @ {step}] " + "  ".join(f"{k}={x}" for k, x in v.items()),
                      flush=True)
                log_f.write(json.dumps({"step": step, "val": v}) + "\n")
                log_f.flush()
            comparison_grid(model, val, cfg, out / "samples" / f"step_{step:06d}.png")
            save_checkpoint(ckpt_path, model, opt, scaler, step)
            model.train()
            t0 = time.time()  # don't count eval time in steps_per_s

    log_f.close()
    metrics = cfg["eval"].get("metrics", True)
    print("Training done. Final " + ("evaluation" if metrics else "comparison grids")
          + " on test + held-out:")
    run_evaluation(model, data, cfg, step, metrics=metrics)


if __name__ == "__main__":
    main()
