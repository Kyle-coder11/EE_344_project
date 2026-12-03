"""Photo datasets from the Hugging Face Hub (parquet files), pinned to one commit.

Used by vaesr.data.prepare when a config has `data.source: hf`, e.g. Stanford Cars, Stanford Dogs
(training: real photos, cut to hr_size x hr_size) or STL-10 (96x96, used only as model INPUT).

    data:
      source: hf
      dataset_name: stanford_cars          # local download folder (<data root>/stanford_cars)
      prepared_name: photos/cars192        # "photos/..." = its own subfolder of the cache
      hr_size: 192                         # every image becomes hr_size x hr_size
      min_side: 192                        # skip photos whose short side is smaller (default
                                           #   hr_size): the 192x192 image is never enlarged
      train_classes: [car]                 # class names (labels 0, 1, ...)
      heldout_classes: []
      hf:
        repo: tanganke/stanford_cars
        revision: 9abf6cf7d6dfa7b95152a0d6e791ea9435b47a40   # commit: report it in the write-up
        image_column: image                # (default image)
        label_column: label                # (default label)
        splits: {train: train, test: test} # our split -> the repo's file prefix data/<prefix>-*
        label_ids: null                    # null: the whole dataset is train_classes[0];
                                           #   {car: 2, dog: 5}: keep only those dataset labels

Each photo is cut to its largest centred square and resized to hr_size (PIL antialiases when
shrinking). Splits: train = the repo's train files minus a random val_fraction (val), test = its
test files. There are no held-out classes, so the prepared file has no 'heldout' split.

Only the listed parquet files are downloaded (huggingface_hub.snapshot_download with
allow_patterns), e.g. not the 7 corrupted copies of the test set in tanganke/stanford_cars.
huggingface_hub and pyarrow are preinstalled on Colab; no account or token is needed.
"""
import io
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import torch
from PIL import Image

from vaesr.paths import raw_dir

DEFAULT_SPLITS = {"train": "train", "test": "test"}


def _settings(cfg):
    h = dict(cfg["data"]["hf"])
    h.setdefault("image_column", "image")
    h.setdefault("label_column", "label")
    h.setdefault("splits", DEFAULT_SPLITS)
    h.setdefault("label_ids", None)
    return h


def fetch(cfg):
    """{our split: [parquet paths]} for the configured repo @ revision (downloads what's missing)."""
    from huggingface_hub import snapshot_download

    h, root = _settings(cfg), raw_dir(cfg)
    prefixes = h["splits"]
    print(f"Fetching {h['repo']} @ {str(h['revision'])[:10]} "
          f"(splits {', '.join(f'{k}={v}' for k, v in prefixes.items())}) ...")
    snapshot_download(repo_id=h["repo"], repo_type="dataset", revision=h["revision"],
                      local_dir=root,
                      allow_patterns=[f"data/{p}-*.parquet" for p in prefixes.values()])
    files = {s: sorted((root / "data").glob(f"{p}-*.parquet")) for s, p in prefixes.items()}
    missing = [f"data/{prefixes[s]}-*.parquet" for s, f in files.items() if not f]
    if missing:
        raise SystemExit(f"No files {missing} in {h['repo']} @ {h['revision']} (downloaded to {root})")
    return files


def _decode(data, size, min_side):
    """(size, size, 3) uint8 from encoded image bytes, or None if the short side < min_side."""
    im = Image.open(io.BytesIO(data))
    w, h = im.size
    if min(w, h) < min_side:
        return None
    im.draft("RGB", (size, size))  # JPEG: decode at a reduced scale that is still >= size (fast)
    im = im.convert("RGB")
    w, h = im.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    im = im.crop((left, top, left + s, top + s))
    if s != size:
        im = im.resize((size, size), Image.BICUBIC)  # antialiased when shrinking
    return np.asarray(im)


def _read_split(files, h, names, size, min_side):
    """(hr uint8 (N, 3, size, size), label (N,), n_skipped) for one split's parquet files."""
    import pyarrow.parquet as pq

    lookup = ({int(h["label_ids"][n]): i for i, n in enumerate(names)} if h["label_ids"]
              else None)
    blobs, labels = [], []
    for f in files:
        cols = [h["image_column"]] + ([h["label_column"]] if lookup else [])
        table = pq.read_table(f, columns=cols)
        images = table.column(h["image_column"]).to_pylist()  # [{"bytes": ..., "path": ...}]
        if lookup:
            for img, lab in zip(images, table.column(h["label_column"]).to_pylist()):
                if lab in lookup:
                    blobs.append(img["bytes"])
                    labels.append(lookup[lab])
        else:
            blobs += [img["bytes"] for img in images]
            labels += [0] * len(images)
        del table, images

    out = np.empty((len(blobs), size, size, 3), dtype=np.uint8)
    keep = np.zeros(len(blobs), dtype=bool)
    # PIL releases the GIL while decoding, so threads use every CPU core.
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 2) as pool:
        for i, arr in enumerate(pool.map(partial(_decode, size=size, min_side=min_side), blobs)):
            if arr is not None:
                out[i], keep[i] = arr, True
    hr = torch.from_numpy(out[keep]).permute(0, 3, 1, 2).contiguous()
    return hr, torch.tensor(labels, dtype=torch.long)[torch.from_numpy(keep)], int((~keep).sum())


def build(cfg):
    """The prepared dict (same format as the Fruits-360 one, without 'heldout')."""
    d, h = cfg["data"], _settings(cfg)
    names = list(d["train_classes"])
    if not h["label_ids"] and len(names) != 1:
        raise ValueError("data.hf.label_ids is needed to split a dataset into several "
                         f"train_classes ({names}); without it the whole dataset is one class.")
    size = d["hr_size"]
    min_side = d.get("min_side", size)
    files = fetch(cfg)

    data = {"class_names": names, "num_train_classes": len(names)}
    for split in files:
        hr, label, skipped = _read_split(files[split], h, names, size, min_side)
        print(f"  {split:<8} {len(label):>6,} images at {size}x{size}"
              + (f" (skipped {skipped:,} with short side < {min_side} px)" if skipped else ""))
        data[split] = {"hr": hr, "label": label}

    if "train" in data:  # val = a random val_fraction of train (monitoring only)
        rng = np.random.default_rng(cfg["seed"])
        is_val = torch.from_numpy(rng.random(len(data["train"]["label"])) < d["val_fraction"])
        tr = data["train"]
        data["val"] = {k: v[is_val] for k, v in tr.items()}
        data["train"] = {k: v[~is_val] for k, v in tr.items()}
        print(f"  -> train {len(data['train']['label']):,} / val {len(data['val']['label']):,}")
    return data
