"""Train a CVAE (or the CNN-L1 baseline). Resumes automatically from the run's last checkpoint.

    python -m vaesr.train --config configs/cvae_x4.yaml
    python -m vaesr.train --config configs/cvae_x4.yaml --set train.steps=300 name=smoke

Writes to <out_root>/runs/<name>/ (on Google Drive in Colab):
    config.yaml, log.jsonl, ckpt_last.pt, samples/step_*.png, and at the end metrics.json +
    eval_test.png / eval_heldout.png (see vaesr.eval.evaluate).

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


def main():
    cfg, _ = cli(__doc__)
    t = cfg["train"]
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no GPU found. In Colab: Runtime > Change runtime type > T4 GPU.")
    # Fixed input sizes (25x25 -> 100x100): let cuDNN pick the fastest conv kernels once.
    torch.backends.cudnn.benchmark = True

    out = run_dir(cfg)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    data = load_prepared(prepared_file(cfg), device)
    scale, thr = cfg["data"]["scale"], cfg["data"]["fg_threshold"]
    train, val = Split(data["train"], scale, thr), Split(data["val"], scale, thr)
    num_classes = data["num_train_classes"]

    model = build_model(cfg, num_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=0.0)
    use_amp = t["amp"] and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = SRLoss(cfg, device)

    step, ckpt_path = 0, out / "ckpt_last.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        scaler.load_state_dict(ckpt["scaler"])
        step = ckpt["step"]
        print(f"Resumed from step {step} ({ckpt_path})")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Run {cfg['name']}: {n_params / 1e6:.2f}M params, {len(train):,} train images, "
          f"device={device}, amp={use_amp}, out={out}")

    log_f = open(out / "log.jsonl", "a")
    acc, t0, last = {}, time.time(), step
    model.train()
    while step < t["steps"]:
        batch = train.random_batch(t["batch_size"])
        label = None
        if model.class_cond:
            drop = torch.rand(len(batch["label"]), device=device) < LABEL_DROPOUT
            label = torch.where(drop, torch.full_like(batch["label"], num_classes), batch["label"])

        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            sr, kl = model(batch["lr"], batch["hr"], label)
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
            print("  ".join(f"{k}={v}" for k, v in row.items()), flush=True)
            log_f.write(json.dumps(row) + "\n")
            log_f.flush()
            acc, t0, last = {}, time.time(), step

        if step % t["eval_every"] == 0 or step == t["steps"]:
            v = evaluate_split(model, val, cfg, limit=t["val_images"])
            print(f"[val @ {step}] " + "  ".join(f"{k}={x}" for k, x in v.items()), flush=True)
            log_f.write(json.dumps({"step": step, "val": v}) + "\n")
            log_f.flush()
            comparison_grid(model, val, cfg, out / "samples" / f"step_{step:06d}.png")
            save_checkpoint(ckpt_path, model, opt, scaler, step)
            model.train()
            t0 = time.time()  # don't count eval time in steps_per_s

    log_f.close()
    print("Training done. Final evaluation on test + held-out:")
    run_evaluation(model, data, cfg, step)


if __name__ == "__main__":
    main()
