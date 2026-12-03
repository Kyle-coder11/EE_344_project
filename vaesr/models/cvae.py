"""VarSR-style conditional VAE for x4 super-resolution (project plan section 4.1).

    LR --E_lr--> F --prior--> (mu_p, logvar_p)
    HR --unshuffle--> [.., F] --posterior--> (mu_q, logvar_q)          (training only)
    z ~ q (train) or p (test);  SR = bicubic(LR) + D([F, z])

With use_latent=False the prior/posterior/z disappear and the same network is the deterministic
CNN-L1 baseline.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from vaesr.data.degrade import upsample_bicubic


def conv3(cin, cout):
    return nn.Conv2d(cin, cout, 3, padding=1)


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(conv3(c, c), nn.SiLU(), conv3(c, c))

    def forward(self, x):
        return x + self.body(x)


def gaussian_head(cin, c, z):
    """Small conv net -> 2*z channels (mean and log-variance)."""
    return nn.Sequential(conv3(cin, c), nn.SiLU(), ResBlock(c), conv3(c, 2 * z))


class CVAE(nn.Module):
    def __init__(self, scale=4, channels=64, lr_blocks=6, dec_blocks=6, use_latent=True,
                 z_channels=8, class_cond=False, num_classes=0):
        super().__init__()
        assert scale in (2, 4, 8), "scale must be a power of two"
        c = channels
        self.scale, self.use_latent, self.class_cond = scale, use_latent, class_cond
        self.z_channels = z_channels if use_latent else 0
        self.num_classes = num_classes

        self.lr_encoder = nn.Sequential(conv3(3, c), *[ResBlock(c) for _ in range(lr_blocks)])
        if class_cond:
            # Index num_classes = "unknown" (label dropout during training; held-out classes).
            self.class_emb = nn.Embedding(num_classes + 1, c)
        if use_latent:
            self.prior = gaussian_head(c, c, z_channels)
            # Posterior sees HR rearranged onto the LR grid (3*scale^2 channels) plus LR features.
            self.posterior = gaussian_head(c + 3 * scale ** 2, c, z_channels)

        self.dec_in = conv3(c + self.z_channels, c)
        self.dec_body = nn.Sequential(*[ResBlock(c) for _ in range(dec_blocks)], conv3(c, c))
        ups = []
        for _ in range(int(math.log2(scale))):
            ups += [conv3(c, 4 * c), nn.PixelShuffle(2), nn.SiLU()]
        self.upsample = nn.Sequential(*ups, conv3(c, 3))
        nn.init.zeros_(self.upsample[-1].weight)  # start as exactly bicubic
        nn.init.zeros_(self.upsample[-1].bias)

    # -- pieces ---------------------------------------------------------------------------
    def encode_lr(self, lr, label=None):
        feat = self.lr_encoder(lr * 2 - 1)
        if self.class_cond:
            if label is None:
                label = torch.full((lr.shape[0],), self.num_classes, device=lr.device)
            feat = feat + self.class_emb(label)[:, :, None, None]
        return feat

    @staticmethod
    def _split(stats):
        mu, logvar = stats.chunk(2, dim=1)
        return mu, logvar.clamp(-10, 5)

    def prior_stats(self, feat):
        return self._split(self.prior(feat))

    def posterior_stats(self, feat, hr):
        hr_grid = F.pixel_unshuffle(hr * 2 - 1, self.scale)
        return self._split(self.posterior(torch.cat([feat, hr_grid], dim=1)))

    def decode(self, lr, feat, z=None):
        h = feat if z is None else torch.cat([feat, z], dim=1)
        h = self.dec_in(h)
        h = h + self.dec_body(h)
        return upsample_bicubic(lr, self.scale) + self.upsample(h)

    # -- training -------------------------------------------------------------------------
    def forward(self, lr, hr, label=None, prior_mean=False):
        """Training pass. Returns (SR with z from the posterior, KL map (N, z, h, w), SR_prior).

        SR_prior is the output decoded from z = mu_p, the "model mean" that evaluation scores;
        only computed with prior_mean=True (loss.prior_l1 > 0, the hybrid loss), else None.
        """
        feat = self.encode_lr(lr, label)
        if not self.use_latent:
            return self.decode(lr, feat), None, None
        mu_p, logvar_p = self.prior_stats(feat)
        mu_q, logvar_q = self.posterior_stats(feat, hr)
        z = mu_q + torch.randn_like(mu_q) * (0.5 * logvar_q).exp()
        sr_prior = self.decode(lr, feat, mu_p) if prior_mean else None
        # KL in float32: under fp16 autocast, (mu_q - mu_p)^2 / exp(logvar_p) can overflow.
        mu_p, logvar_p, mu_q, logvar_q = (t.float() for t in (mu_p, logvar_p, mu_q, logvar_q))
        kl = 0.5 * (logvar_p - logvar_q
                    + (logvar_q.exp() + (mu_q - mu_p) ** 2) / logvar_p.exp() - 1)
        return self.decode(lr, feat, z), kl, sr_prior

    # -- inference ------------------------------------------------------------------------
    @torch.no_grad()
    def sample(self, lr, label=None, temperature=1.0):
        """z ~ p(z|LR). temperature=0 gives the prior-mean ("mean") output."""
        feat = self.encode_lr(lr, label)
        if not self.use_latent:
            return self.decode(lr, feat).clamp(0, 1)
        mu_p, logvar_p = self.prior_stats(feat)
        z = mu_p + temperature * torch.randn_like(mu_p) * (0.5 * logvar_p).exp()
        return self.decode(lr, feat, z).clamp(0, 1)

    @torch.no_grad()
    def reconstruct(self, lr, hr, label=None):
        """z = posterior mean. Only for diagnostics: compare with sample(temperature=0)."""
        feat = self.encode_lr(lr, label)
        if not self.use_latent:
            return self.decode(lr, feat).clamp(0, 1)
        mu_q, _ = self.posterior_stats(feat, hr)
        return self.decode(lr, feat, mu_q).clamp(0, 1)


def build_model(cfg, num_classes):
    m = cfg["model"]
    return CVAE(scale=cfg["data"]["scale"], channels=m["channels"], lr_blocks=m["lr_blocks"],
                dec_blocks=m["dec_blocks"], use_latent=m["use_latent"],
                z_channels=m["z_channels"], class_cond=m["class_cond"], num_classes=num_classes)
