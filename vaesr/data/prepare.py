"""Build the train/val/test/heldout splits as ONE uint8 tensor file, with a Drive cache.

Cold-start order (fastest first):
    1. local file up to date            -> nothing to do
    2. Drive cache up to date (Colab)   -> copy one ~0.4 GB file, no download, no JPEG decoding
    3. otherwise                        -> download (vaesr.data.download), decode, save locally,
                                           and save to the Drive cache for the next session

Every image is stored at data.hr_size x data.hr_size (default 100; 200 for cvae_x2_200.yaml).

    python -m vaesr.data.prepare --config configs/cvae_x4.yaml

data.source picks where the images come from:
    git (default)  Fruits-360 via a sparse git checkout (vaesr.data.download); splits below
    hf             a photo dataset on the Hugging Face Hub (vaesr.data.hf): Stanford Cars,
                   Stanford Dogs, STL-10; train / val / test, no heldout split

Fruits-360 splits (project plan section 2):
    train   Training/ images of train classes, minus val
    val     random val_fraction of Training/ images of train classes (monitoring only)
    test    Test/ images of train classes
    heldout Test/ images of held-out classes (never trained on)
"""
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import torch
from PIL import Image

from vaesr.config import cli
from vaesr.data.download import fetch
from vaesr.paths import cache_file, prepared_file, raw_dir


def _read(path, size):
    """Image as (size, size, 3) uint8: padded to a square with white, then resized.

    Padding (not stretching) is how the official 100x100 branch was made from the original-size
    crops, so a 200x200 image built here, downsampled x2, looks like a real 100x100 dataset image.
    100x100-branch images are already square and 100x100: they pass through unchanged.
    """
    im = Image.open(path).convert("RGB")
    w, h = im.size
    if w != h:
        s = max(w, h)
        canvas = Image.new("RGB", (s, s), (255, 255, 255))
        canvas.paste(im, ((s - w) // 2, (s - h) // 2))
        im = canvas
    if im.size != (size, size):
        im = im.resize((size, size), Image.BICUBIC)  # PIL antialiases when shrinking
    return np.asarray(im)


def _load_images(paths, size):
    # Filled in place: no list of arrays + np.stack copy (matters at 200x200: ~1 GB for train).
    out = np.empty((len(paths), size, size, 3), dtype=np.uint8)
    # PIL releases the GIL while decoding, so threads use every CPU core.
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 2) as pool:
        for i, im in enumerate(pool.map(partial(_read, size=size), paths)):
            out[i] = im
    return torch.from_numpy(out).permute(0, 3, 1, 2).contiguous()  # (N, 3, H, W)


def _source(cfg):
    src = cfg["data"].get("source", "git")
    if src not in ("git", "hf"):
        raise ValueError(f"data.source must be 'git' (Fruits-360) or 'hf' (Hugging Face), got {src!r}")
    return src


def _meta(cfg):
    """What the prepared file was built from; a cached file is reused only if this matches."""
    d = cfg["data"]
    if _source(cfg) == "hf":
        return {"source": "hf", "hf": d["hf"], "train_classes": list(d["train_classes"]),
                "hr_size": d["hr_size"], "min_side": d.get("min_side", d["hr_size"]),
                "val_fraction": d["val_fraction"], "seed": cfg["seed"]}
    # Fruits-360: unchanged keys, so existing caches (subset24, osz24_200) stay valid.
    meta = {k: d[k] for k in ("commit", "train_classes", "heldout_classes", "val_fraction")} | {
        "seed": cfg["seed"]}
    # Only recorded when not the default, so existing 100x100 caches (subset24) stay valid.
    if d.get("hr_size", 100) != 100:
        meta["hr_size"] = d["hr_size"]
    return meta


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
    if _source(cfg) == "hf":
        from vaesr.data import hf
        data = {"meta": _meta(cfg), **hf.build(cfg)}
    else:
        data = _build_fruits(cfg)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, out_path)
    out_path.with_suffix(".json").write_text(json.dumps(_meta(cfg), indent=2))
    print(f"Saved {out_path} ({out_path.stat().st_size / 1e6:.0f} MB)")


def _build_fruits(cfg):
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
        data[name] = {"hr": _load_images(paths, d.get("hr_size", 100)),
                      "label": torch.from_numpy(labels).long()}
    return data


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
