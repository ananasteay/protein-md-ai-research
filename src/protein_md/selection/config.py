import tomllib
from pathlib import Path

from .. import config

DEFAULT_PROTOCOL = config.path("configs/conformer_selection/protocol.toml")


def load(path: Path = DEFAULT_PROTOCOL) -> dict:
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    if cfg["status"] not in ("pilot", "frozen"):
        raise ValueError(f"unknown protocol status {cfg['status']!r}")
    if cfg["pilot"]["seed_base"] == cfg["confirmatory"]["seed_base"]:
        raise ValueError("pilot and confirmatory seed sets must be disjoint")
    validate(cfg)
    return cfg


def validate(cfg: dict) -> None:
    conf, stats, pool = cfg["confirmatory"], cfg["statistics"], cfg["pool"]
    prim = conf["primary"]
    if prim["alpha_l_fraction"] != pool["primary"]["alpha_l_fraction"] or prim["k"] != pool["primary"]["k"]:
        raise ValueError("confirmatory.primary disagrees with pool.primary")
    if prim["features"] not in cfg["features"]["full"]:
        raise ValueError("primary features are not in features.full")
    if prim["k"] in conf["consistency_k"] or not {prim["k"], *conf["consistency_k"]} <= set(pool["k_full"]):
        raise ValueError("primary k and consistency_k must be distinct members of pool.k_full")
    if conf["secondary_n_pools"] > prim["n_pools"]:
        raise ValueError("secondary cells cannot use more pools than the primary cell")
    pairs = [tuple(c) for c in stats["contrasts"]]
    if len(set(pairs)) != len(pairs) or any(a != "flow_guided" for a, _ in pairs):
        raise ValueError("contrasts must be distinct pairs with flow_guided first")
    for key in ("equivalence_pair", "non_inferiority_pair"):
        if tuple(stats[key]) not in pairs:
            raise ValueError(f"statistics.{key} must be one of the declared contrasts")
    if not isinstance(stats["bootstrap_seed"], int) or isinstance(stats["bootstrap_seed"], bool):
        raise ValueError("statistics.bootstrap_seed must be an integer")
    margin = stats["equivalence_margin"]
    if cfg["status"] == "frozen" and not (isinstance(margin, float) and 0 < margin < 0.5):
        raise ValueError("a frozen protocol needs a numeric equivalence margin in (0, 0.5)")
    if not isinstance(margin, (float, str)) or (isinstance(margin, str) and margin != "unset"):
        raise ValueError("equivalence_margin must be a number or the string 'unset'")
    if any(m == margin for m in stats["sensitivity_margins"]):
        raise ValueError("sensitivity margins must differ from the decision margin")
