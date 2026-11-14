"""Build the train/val/test/heldout splits as ONE uint8 tensor file, with a Drive cache.

Cold-start order (fastest first):
    1. local file up to date            -> nothing to do
    2. Drive cache up to date (Colab)   -> copy one ~0.4 GB file, no download, no JPEG decoding
    3. otherwise                        -> download (vaesr.data.download), decode, save locally,
                                           and save to the Drive cache for the next session

    python -m vaesr.data.prepare --config configs/cvae_x4.yaml

Splits (project plan section 2):
    train   Training/ images of train classes, minus val
    val     random val_fraction of Training/ images of train classes (monitoring only)
    test    Test/ images of train classes
    heldout Test/ images of held-out classes (never trained on)
"""
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

from vaesr.config import cli
from vaesr.data.download import fetch
from vaesr.paths import cache_file, prepared_file, raw_dir


def _read(path, size=100):
    im = Image.open(path).convert("RGB")
    if im.size != (size, size):
        im = im.resize((size, size), Image.BICUBIC)
    return np.asarray(im)


def _load_images(paths):
    # PIL releases the GIL while decoding, so threads use every CPU core.
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 2) as pool:
        out = np.stack(list(pool.map(_read, paths, chunksize=256)))
    return torch.from_numpy(out).permute(0, 3, 1, 2).contiguous()  # (N, 3, H, W)


def _meta(cfg):
    d = cfg["data"]
    return {k: d[k] for k in ("commit", "train_classes", "heldout_classes", "val_fraction")} | {
        "seed": cfg["seed"]}


def _is_current(path, cfg):
    meta = path.with_suffix(".json")
    return path.exists() and meta.exists() and json.loads(meta.read_text()) == _meta(cfg)


def _copy(src, dst):
    """Copy data then metadata; the .json is written last, so it only exists for complete files."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    shutil.copyfile(src.with_suffix(".json"), dst.with_suffix(".json"))


def build(cfg, out_path):
    d = cfg["data"]
    root = fetch(cfg)
    train_classes, heldout_classes = list(d["train_classes"]), list(d["heldout_classes"])

    def listing(split, classes, label_offset=0):
        paths, labels = [], []
        for i, c in enumerate(classes):
            files = sorted((root / split / c).glob("*.jpg"))
            paths += files
            labels += [label_offset + i] * len(files)
        return paths, np.array(labels)

    tr_paths, tr_labels = listing("Training", train_classes)
    rng = np.random.default_rng(cfg["seed"])
    is_val = rng.random(len(tr_paths)) < d["val_fraction"]
    te_paths, te_labels = listing("Test", train_classes)
    # Held-out labels continue after the train classes, so class_names[label] always works.
    ho_paths, ho_labels = listing("Test", heldout_classes, label_offset=len(train_classes))

    splits = {
        "train": ([p for p, v in zip(tr_paths, is_val) if not v], tr_labels[~is_val]),
        "val": ([p for p, v in zip(tr_paths, is_val) if v], tr_labels[is_val]),
        "test": (te_paths, te_labels),
        "heldout": (ho_paths, ho_labels),
    }
    data = {"meta": _meta(cfg), "class_names": train_classes + heldout_classes,
            "num_train_classes": len(train_classes)}
    for name, (paths, labels) in splits.items():
        print(f"  decoding {name:<8} {len(paths):>6,} images")
        data[name] = {"hr": _load_images(paths), "label": torch.from_numpy(labels).long()}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, out_path)
    out_path.with_suffix(".json").write_text(json.dumps(_meta(cfg), indent=2))
    print(f"Saved {out_path} ({out_path.stat().st_size / 1e6:.0f} MB)")


def prepare(cfg):
    out_path, cache = prepared_file(cfg), cache_file(cfg)
    if _is_current(out_path, cfg):
        print(f"Up to date: {out_path}")
    elif cache is not None and _is_current(cache, cfg):
        print(f"Restoring from Drive cache: {cache}")
        _copy(cache, out_path)
    else:
        build(cfg, out_path)
        if cache is not None:
            print(f"Saving to Drive cache for next session: {cache}")
            _copy(out_path, cache)
    return out_path


if __name__ == "__main__":
    cfg, _ = cli(__doc__)
    prepare(cfg)
