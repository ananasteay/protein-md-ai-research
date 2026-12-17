import tomllib
from pathlib import Path

from .. import config

DEFAULT_CONFIG = config.path("configs/alanine_dipeptide/experiment.toml")


def validate(cfg: dict) -> dict:
    ref = cfg["reference"]
    splits = [ref[k] for k in ("train", "dev", "test")]
    flat = [i for split in splits for i in split]
    if len(flat) != len(set(flat)):
        raise ValueError("train/dev/test trajectory indices overlap")
    if min(flat) < 0 or max(flat) >= ref["n_trajectories"]:
        raise ValueError("split index outside [0, n_trajectories)")
    if not all(splits):
        raise ValueError("train, dev and test splits must be non-empty")
    return cfg


def load(path: Path = DEFAULT_CONFIG) -> dict:
    with open(path, "rb") as f:
        return validate(tomllib.load(f))
