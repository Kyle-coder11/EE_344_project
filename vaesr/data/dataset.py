"""Load the prepared file and produce (lr, hr, mask, label) batches directly on the GPU.

The whole subset is a few hundred MB of uint8, so it sits on the device; batches are sliced,
augmented (flips / 90-degree rotations: fruit has no canonical orientation) and degraded there.
"""
import torch

from vaesr.data.degrade import downsample, foreground_mask


def load_prepared(path, device="cpu"):
    data = torch.load(path, map_location="cpu", weights_only=False)
    for split in ("train", "val", "test", "heldout"):
        data[split] = {k: v.to(device) for k, v in data[split].items()}
    return data


class Split:
    """One split (dict with uint8 'hr' (N,3,H,W) and 'label' (N,)) that yields batches."""

    def __init__(self, split: dict, scale: int, fg_threshold: float = 0.94):
        self.hr_u8, self.label = split["hr"], split["label"]
        self.scale, self.fg_threshold = scale, fg_threshold

    def __len__(self):
        return len(self.label)

    def batch(self, idx, augment=False):
        hr = self.hr_u8[idx].float() / 255.0
        if augment:
            if torch.rand(()) < 0.5:
                hr = hr.flip(-1)
            hr = torch.rot90(hr, int(torch.randint(4, ())), dims=(-2, -1))
        return {
            "lr": downsample(hr, self.scale),
            "hr": hr,
            "mask": foreground_mask(hr, self.fg_threshold),
            "label": self.label[idx],
        }

    def random_batch(self, batch_size, generator=None):
        idx = torch.randint(len(self), (batch_size,), device=self.label.device,
                            generator=generator)
        return self.batch(idx, augment=True)

    def iterate(self, batch_size, limit=None):
        """Deterministic pass over the first `limit` images (no augmentation)."""
        n = len(self) if limit is None else min(limit, len(self))
        for start in range(0, n, batch_size):
            idx = torch.arange(start, min(start + batch_size, n), device=self.label.device)
            yield self.batch(idx)

    def evenly_spaced(self, k):
        """k images spread across the split (so every class tends to appear) for figures."""
        idx = torch.linspace(0, len(self) - 1, k, device=self.label.device).long()
        return self.batch(idx)
