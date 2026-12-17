import tomllib
from pathlib import Path

from .. import config

DEFAULT_PROTOCOL = config.path("configs/factor_xa/protocol.toml")


def load_protocol(path: Path = DEFAULT_PROTOCOL) -> dict:
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    stages = cfg["stages"]
    for name, st in stages.items():
        for key in ("after", "checkpoint_from"):
            if key in st and st[key] not in stages:
                raise ValueError(f"stage {name!r}: {key} references unknown stage {st[key]!r}")
        if not (config.ROOT / st["mdp"]).is_file():
            raise FileNotFoundError(config.ROOT / st["mdp"])
    return cfg
