"""Load the prepared file and produce (lr, hr, mask, label) batches directly on the GPU.

The whole subset is a few hundred MB to a few GB of uint8, so it sits on the device; batches are
sliced, augmented and degraded there.

Augmentation (data.augment):
    dihedral  flips + 90-degree rotations (default): fruit has no canonical orientation
    hflip     left-right flips only: photos (cars, dogs) have an up and a down
    none      no augmentation
"""
import torch

from vaesr.data.degrade import downsample, foreground_mask

SPLITS = ("train", "val", "test", "heldout")
AUGMENT_MODES = ("dihedral", "hflip", "none")


def load_prepared(path, device="cpu"):
    """The prepared dict, with every split it has on `device`. Photo datasets have no
    'heldout' split (no held-out classes), so only the splits present are moved."""
    data = torch.load(path, map_location="cpu", weights_only=False)
    for split in SPLITS:
        if split in data:
            data[split] = {k: v.to(device) for k, v in data[split].items()}
    return data


class Split:
    """One split (dict with uint8 'hr' (N,3,H,W) and 'label' (N,)) that yields batches."""

    def __init__(self, split: dict, scale: int, fg_threshold=0.94, augment_mode="dihedral"):
        if augment_mode not in AUGMENT_MODES:
            raise ValueError(f"data.augment must be one of {AUGMENT_MODES}, got {augment_mode!r}")
        self.hr_u8, self.label = split["hr"], split["label"]
        self.scale, self.fg_threshold, self.augment_mode = scale, fg_threshold, augment_mode

    def __len__(self):
        return len(self.label)

    def batch(self, idx, augment=False):
        hr = self.hr_u8[idx].float() / 255.0
        if augment and self.augment_mode != "none":
            if torch.rand(()) < 0.5:
                hr = hr.flip(-1)
            if self.augment_mode == "dihedral":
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
