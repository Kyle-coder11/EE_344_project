"""The ONE degradation op, plus bicubic upsampling and the foreground mask.

Everything (training pairs, baselines, LR-consistency metric) must call these functions, so the
degradation is identical everywhere (project plan section 2, item 4).
All tensors are float in [0, 1], shape (N, 3, H, W).
"""
import torch
import torch.nn.functional as F


def downsample(hr: torch.Tensor, scale: int) -> torch.Tensor:
    h, w = hr.shape[-2:]
    lr = F.interpolate(hr, size=(h // scale, w // scale), mode="bicubic",
                       antialias=True, align_corners=False)
    return lr.clamp(0, 1)


def upsample_bicubic(lr: torch.Tensor, scale: int) -> torch.Tensor:
    h, w = lr.shape[-2:]
    up = F.interpolate(lr, size=(h * scale, w * scale), mode="bicubic", align_corners=False)
    return up.clamp(0, 1)


def foreground_mask(hr: torch.Tensor, threshold=0.94) -> torch.Tensor:
    """1 where the pixel is fruit, 0 where it is (near-)white background. Shape (N, 1, H, W).

    threshold=None (photo datasets, data.fg_threshold: null): there is no background to leave
    out, so every pixel counts. The masked L1 then equals plain L1 and the "fg" metrics equal
    the whole-image ones.
    """
    if threshold is None:
        return torch.ones_like(hr[:, :1])
    return (hr.amin(dim=1, keepdim=True) < threshold).to(hr.dtype)
