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
    seeds = cfg.get("replicas", {}).get("gen_seeds")
    if not seeds or len(set(seeds)) != len(seeds) or not all(isinstance(x, int) and 0 < x < 2**31 - 1 for x in seeds):
        raise ValueError("[replicas].gen_seeds must list distinct integers in (0, 2**31 - 1), one per replica")
    for name, st in stages.items():
        prev = st.get("after")
        if st.get("shared") and prev and not stages[prev].get("shared"):
            raise ValueError(f"shared stage {name!r} cannot follow per-replica stage {prev!r}")
    return cfg
