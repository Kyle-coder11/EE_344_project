"""Where data and outputs live, on Colab and locally.

Colab:  data    -> /content/datasets              (fast VM disk, wiped each session)
        outputs -> /content/drive/MyDrive/EE344   (persistent; falls back to /content/outputs
                                                   with a warning if Drive is not mounted)
Local:  data    -> <repo>/datasets
        outputs -> <repo>/outputs

Override either with the environment variables VAESR_DATA / VAESR_OUT, e.g. to point every
teammate at a shared Drive folder.

Grouping: a run name or data.prepared_name may contain "/" to keep a family of experiments in
its own subfolder. The photo (Stanford Cars / Dogs, STL-10) configs use "photos/...":
    name: photos/cvae_cars_x2_192      -> <out>/runs/photos/cvae_cars_x2_192/   (checkpoints)
    prepared_name: photos/cars192      -> <out>/cache/photos/cars192.pt         (Drive cache)
The Fruits-360 runs keep their old places (runs/<name>/), so resuming them still works.
"""
import importlib.util
import os
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def in_colab() -> bool:
    # find_spec (not sys.modules) so this also works in `!python -m ...` subprocesses.
    try:
        return importlib.util.find_spec("google.colab") is not None
    except ModuleNotFoundError:  # no `google` package at all
        return False


def data_root() -> Path:
    if os.environ.get("VAESR_DATA"):
        return Path(os.environ["VAESR_DATA"])
    return Path("/content/datasets") if in_colab() else REPO_ROOT / "datasets"


def out_root() -> Path:
    if os.environ.get("VAESR_OUT"):
        return Path(os.environ["VAESR_OUT"])
    if in_colab():
        drive = Path("/content/drive/MyDrive")
        if drive.is_dir():
            return drive / "EE344"
        warnings.warn("Google Drive is not mounted: outputs go to /content/outputs and are "
                      "LOST when the runtime resets. Mount Drive first.")
        return Path("/content/outputs")
    return REPO_ROOT / "outputs"


def raw_dir(cfg) -> Path:
    return data_root() / cfg["data"]["dataset_name"]


def prepared_file(cfg) -> Path:
    return data_root() / "prepared" / f"{cfg['data']['prepared_name']}.pt"


def cache_file(cfg):
    """Persistent copy of the prepared file on Google Drive (Colab only), else None."""
    if os.environ.get("VAESR_CACHE"):
        return Path(os.environ["VAESR_CACHE"]) / f"{cfg['data']['prepared_name']}.pt"
    if in_colab() and Path("/content/drive/MyDrive").is_dir():
        return out_root() / "cache" / f"{cfg['data']['prepared_name']}.pt"
    return None


def run_dir(cfg) -> Path:
    return out_root() / "runs" / cfg["name"]
