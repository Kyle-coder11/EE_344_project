"""YAML configs with `base:` inheritance and command-line overrides.

    cfg = load_config("configs/cvae_x4.yaml", ["train.steps=500", "name=smoke"])
"""
import argparse
import copy
from pathlib import Path

import yaml


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _load(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    if base:
        cfg = _merge(_load(path.parent / base), cfg)
    return cfg


def load_config(path, overrides=()) -> dict:
    cfg = _load(Path(path))
    for item in overrides:
        key, _, value = item.partition("=")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)  # "500" -> 500, "true" -> True, "0.1" -> 0.1
    return cfg


def cli(description: str, add_args=None) -> tuple[dict, argparse.Namespace]:
    """Standard CLI: --config FILE [--set key=value ...]. add_args(parser) adds extra options."""
    ap = argparse.ArgumentParser(description=description,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="e.g. configs/cvae_x4.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override config values, e.g. train.steps=500 name=smoke")
    if add_args:
        add_args(ap)
    args = ap.parse_args()
    return load_config(args.config, args.set), args
