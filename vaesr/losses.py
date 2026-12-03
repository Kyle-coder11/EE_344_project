"""Training loss (project plan section 4.2):

    L = l1 * L1_masked(SR, HR) + lpips * LPIPS(SR, HR)
      + prior_l1 * L1_masked(SR_prior, HR)                    # hybrid loss, optional
      + beta(t) * max(KL_c, free_bits) summed over latent channels c, / (#HR values)

SR is decoded from a posterior sample of z (what the CVAE is trained on). SR_prior is decoded
from z = mu_p, which is what evaluation and the figures call the "model mean". Without the hybrid
term that output is never trained directly (Sohn et al. 2015, "Learning Structured Output
Representation using Deep Conditional Generative Models", hybrid CVAE + GSNN objective).

Free bits (Kingma et al. 2016): each latent channel's KL (nats per latent element, averaged over
the batch and positions) is not penalised below `free_bits`, so the optimiser has no reason to
switch a channel off: a guard against posterior collapse. 0 = plain KL.

Every new key is optional (.get with an "off" default), so older configs train exactly as before.
"""
import torch


def masked_l1(sr, hr, mask, bg_weight):
    w = bg_weight + (1 - bg_weight) * mask          # (N,1,H,W): fruit 1.0, background bg_weight
    return (w * (sr - hr).abs()).mean() / w.mean()


def beta_at(step, beta_max, warmup):
    return beta_max * min(1.0, step / warmup) if warmup > 0 else beta_max


def kl_term(kl, hr_values, free_bits=0.0):
    """KL per HR value, with free bits per latent channel.

    kl: (N, C, h, w) map in nats. With free_bits = 0 this equals kl.sum over (C, h, w), averaged
    over the batch, divided by hr_values (the original formulation).
    """
    per_channel = kl.mean(dim=(0, 2, 3))                   # (C,) nats per latent element
    if free_bits > 0:
        per_channel = per_channel.clamp(min=free_bits)
    return per_channel.sum() * kl.shape[2] * kl.shape[3] / hr_values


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
        self.lpips = LPIPSLoss(device) if self.c.get("lpips", 0) > 0 else None
        self.prior_l1 = self.c.get("prior_l1", 0.0)
        self.free_bits = self.c.get("free_bits", 0.0)

    @property
    def needs_prior_mean(self):
        """Whether the model must also decode z = mu_p (costs one more decoder pass)."""
        return self.prior_l1 > 0

    def __call__(self, sr, kl, batch, step, sr_prior=None):
        """Returns (total loss, dict of detached 0-d tensors for logging). Computed in float32.

        Logs stay on the GPU (no .item()) so the CPU never waits for the GPU each step; the
        training loop converts them to floats only every `log_every` steps.
        """
        sr, hr, mask = sr.float(), batch["hr"], batch["mask"]
        logs = {}
        l1 = masked_l1(sr, hr, mask, self.c["bg_weight"])
        total = self.c["l1"] * l1
        logs["l1"] = l1.detach()
        if self.lpips is not None:
            lp = self.lpips(sr, hr)
            total = total + self.c["lpips"] * lp
            logs["lpips"] = lp.detach()
        if sr_prior is not None and self.prior_l1 > 0:
            l1_prior = masked_l1(sr_prior.float(), hr, mask, self.c["bg_weight"])
            total = total + self.prior_l1 * l1_prior
            logs["l1_prior"] = l1_prior.detach()             # the "model mean" output's L1
        if kl is not None:
            kl = kl.float()
            beta = beta_at(step, self.c["beta_max"], self.c["kl_warmup"])
            total = total + beta * kl_term(kl, hr[0].numel(), self.free_bits)
            logs["kl"] = kl.mean().detach()          # nats per latent element (~0 = collapse)
            logs["beta"] = beta
        logs["loss"] = total.detach()
        return total, logs
