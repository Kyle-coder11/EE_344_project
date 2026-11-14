"""Per-image metrics on [0, 1] tensors (N, 3, H, W). Each returns a (N,) tensor."""
import itertools

import torch


def psnr(sr, hr, mask=None, eps=1e-10):
    """PSNR in dB. With a mask (N,1,H,W), only foreground pixels count."""
    se = (sr - hr) ** 2
    if mask is None:
        mse = se.mean(dim=(1, 2, 3))
    else:
        mse = (se * mask).sum(dim=(1, 2, 3)) / (mask.sum(dim=(1, 2, 3)) * 3).clamp_min(1)
    return 10 * torch.log10(1.0 / (mse + eps))


def pairwise_diversity(samples, mask=None):
    """Mean pairwise L1 distance between K samples of the same input (foreground only if mask).

    samples: list of K tensors (N,3,H,W). Deterministic models score 0.
    """
    dists = []
    for a, b in itertools.combinations(samples, 2):
        d = (a - b).abs()
        if mask is None:
            dists.append(d.mean(dim=(1, 2, 3)))
        else:
            dists.append((d * mask).sum(dim=(1, 2, 3)) / (mask.sum(dim=(1, 2, 3)) * 3).clamp_min(1))
    return torch.stack(dists).mean(0) if dists else torch.zeros(len(samples[0]))
