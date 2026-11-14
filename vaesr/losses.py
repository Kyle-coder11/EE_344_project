"""Training loss (project plan section 4.2):

    L = l1 * L1_masked + lpips * LPIPS + beta(t) * KL / (#HR values)
"""
import torch


def masked_l1(sr, hr, mask, bg_weight):
    w = bg_weight + (1 - bg_weight) * mask          # (N,1,H,W): fruit 1.0, background bg_weight
    return (w * (sr - hr).abs()).mean() / w.mean()


def beta_at(step, beta_max, warmup):
    return beta_max * min(1.0, step / warmup) if warmup > 0 else beta_max


class LPIPSLoss:
    """Lazy wrapper so `lpips` is only imported (and its weights downloaded) when used."""

    def __init__(self, device):
        import lpips  # pip install lpips
        self.net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

    def __call__(self, sr, hr):
        return self.net(sr * 2 - 1, hr * 2 - 1).mean()


class SRLoss:
    def __init__(self, cfg, device):
        self.c = cfg["loss"]
        self.lpips = LPIPSLoss(device) if self.c["lpips"] > 0 else None

    def __call__(self, sr, kl, batch, step):
        """Returns (total loss, dict of detached 0-d tensors for logging). Computed in float32.

        Logs stay on the GPU (no .item()) so the CPU never waits for the GPU each step; the
        training loop converts them to floats only every `log_every` steps.
        """
        sr, hr = sr.float(), batch["hr"]
        logs = {}
        l1 = masked_l1(sr, hr, batch["mask"], self.c["bg_weight"])
        total = self.c["l1"] * l1
        logs["l1"] = l1.detach()
        if self.lpips is not None:
            lp = self.lpips(sr, hr)
            total = total + self.c["lpips"] * lp
            logs["lpips"] = lp.detach()
        if kl is not None:
            kl = kl.float()
            beta = beta_at(step, self.c["beta_max"], self.c["kl_warmup"])
            kl_per_hr_value = kl.sum(dim=(1, 2, 3)).mean() / hr[0].numel()
            total = total + beta * kl_per_hr_value
            logs["kl"] = kl.mean().detach()          # nats per latent element (~0 = collapse)
            logs["beta"] = beta
        logs["loss"] = total.detach()
        return total, logs
