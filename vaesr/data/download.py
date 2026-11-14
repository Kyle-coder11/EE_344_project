"""Fetch only the configured classes of Fruits-360, pinned to one commit.

Uses a sparse, blob-less, depth-1 fetch, so 24 classes download in well under a minute instead
of cloning all ~180k images. Safe to re-run: it only fetches what is missing.

    python -m vaesr.data.download --config configs/cvae_x4.yaml
"""
import subprocess

from vaesr.config import cli
from vaesr.paths import raw_dir

SPLITS = ("Training", "Test")


def _git(root, *args, capture=False):
    res = subprocess.run(["git", "-C", str(root), *args], check=True,
                         capture_output=capture, text=True)
    return res.stdout.strip() if capture else None


def _head(root):
    try:
        return _git(root, "rev-parse", "HEAD", capture=True)
    except subprocess.CalledProcessError:
        return None


def fetch(cfg):
    d = cfg["data"]
    root = raw_dir(cfg)
    classes = list(d["train_classes"]) + list(d["heldout_classes"])
    dirs = [f"{split}/{c}" for split in SPLITS for c in classes]

    if not (root / ".git").is_dir():
        root.mkdir(parents=True, exist_ok=True)
        _git(root, "init", "-q")
        _git(root, "remote", "add", "origin", d["repo_url"])

    _git(root, "sparse-checkout", "set", *dirs)
    if _head(root) != d["commit"]:
        print(f"Fetching {d['repo_url']} @ {d['commit'][:10]} ({len(classes)} classes) ...")
        _git(root, "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", d["commit"])
        _git(root, "checkout", "-q", "FETCH_HEAD")

    missing = [p for p in dirs if not any((root / p).glob("*.jpg"))]
    if missing:
        available = _git(root, "ls-tree", "--name-only", "HEAD", "Training/", capture=True)
        names = sorted(n.split("/", 1)[1] for n in available.splitlines())
        raise SystemExit(f"Missing class folders: {missing}\n"
                         f"Class names at this commit:\n  " + "\n  ".join(names))

    for split in SPLITS:
        n = sum(len(list((root / split / c).glob("*.jpg"))) for c in classes)
        print(f"  {split:<9} {n:>6,} images")
    print(f"Dataset ready at {root}")
    return root


if __name__ == "__main__":
    cfg, _ = cli(__doc__)
    fetch(cfg)
