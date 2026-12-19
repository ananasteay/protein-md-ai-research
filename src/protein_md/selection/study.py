"""Stage A runner: pools x selectors -> per-selection outcomes. The held-out split is the dev trajectory;
the test trajectory is never loaded here."""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .. import config as root_config
from ..generative import config as gen_config
from ..generative import systems
from ..provenance import git_state, hardware, sha256, utc_now, write_json
from . import config as sel_config
from . import density, features, metrics, pool, selectors

_CTX: dict = {}


def prepare(protocol: dict) -> dict:
    cfg = gen_config.load(root_config.path(protocol["reference_config"]))
    _, top, _ = systems.build(cfg)
    quads = systems.backbone_torsions(top)
    heavy = np.array([a.index for a in top.atoms() if a.element.symbol != "H"])
    ref = cfg["reference"]
    heldout = ref[protocol["evaluation"]["heldout_split"]]
    if protocol["evaluation"]["heldout_split"] == "test":
        raise ValueError("the test split is read only through final(), not through the pilot runner")
    trajs = pool.load_trajectories(cfg, ref["train"] + heldout, quads)
    train = ref["train"]
    stride = pool.thinning_stride({i: trajs[i] for i in train})
    ev = np.concatenate([trajs[i].xyz[::protocol["evaluation"]["heldout_stride"]] for i in heldout])
    ev_angles = np.concatenate([trajs[i].angles[::protocol["evaluation"]["heldout_stride"]] for i in heldout])
    return {"protocol": protocol, "trajs": trajs, "train": train, "stride": stride, "heavy": heavy,
            "eval_frames": ev, "eval_angles": ev_angles}


def _init(ctx):
    _CTX.update(ctx)


def run_pool(job: tuple) -> list[dict]:
    pool_id, p_al, ks, feat, flow_seeds, seed, selector_names = job
    c, proto = _CTX, _CTX["protocol"]
    rng = np.random.default_rng(seed)
    pl = pool.build_pool(c["trajs"], c["train"], c["stride"], proto["pool"]["size"], p_al, rng,
                         proto["pool"]["alpha_l_stride"])
    fm = features.fit_feature_map(feat, pl.frames, pl.angles, c["heavy"])
    z, z_ev = fm(pl.frames, pl.angles), fm(c["eval_frames"], c["eval_angles"])
    rows = []
    for k in ks:
        for name in selector_names:
            fn = {**selectors.SELECTORS, **selectors.SECONDARY}[name]
            is_flow = name in selectors.FLOW_BASED
            for fs in (range(flow_seeds) if is_flow else [0]):
                t0 = time.time()
                sd = seed * 100 + fs
                idx = fn(z, k, sd, proto["flow"]) if is_flow else fn(z, k, sd)
                assert len(set(idx.tolist())) == k
                rows.append({"pool": pool_id, "alpha_l_fraction": p_al, "k": k, "features": feat, "selector": name,
                             "flow_seed": fs, "seconds": time.time() - t0,
                             "crr_recall": metrics.crr_recall(idx, pl.is_alpha_l),
                             **metrics.basins_hit(pl.angles, idx),
                             **metrics.coverage(c["eval_frames"], pl.frames[idx], c["heavy"]),
                             "feature_coverage": metrics.feature_coverage(z_ev, z[idx])})
    # L2: held-out density evaluation of the feature flow (no selection involved, no Boltzmann weights)
    dens = []
    for fs in range(flow_seeds):
        ff = selectors.trained_flow(z, seed * 100 + fs, proto["flow"])
        dens.append({"pool": pool_id, "alpha_l_fraction": p_al, "features": feat, "flow_seed": fs,
                     "train_nll": ff.nll(z), "heldout_nll": ff.nll(z_ev), **density.latent_gaussianity(ff.latent(z))})
    return [{"kind": "selection", **r} for r in rows] + [{"kind": "density", **d} for d in dens]


def pilot(protocol: dict, workers: int = 2, n_pools: int | None = None, out: Path | None = None,
          fractions: list[float] | None = None, feats: list[str] | None = None) -> Path:
    ctx = prepare(protocol)
    pp = protocol["pilot"]
    n_pools = n_pools or pp["n_pools"]
    names = list(selectors.SELECTORS) + list(selectors.SECONDARY)
    jobs = [(i, p, protocol["pool"]["k_pilot"], f, pp["flow_seeds"], pp["seed_base"] + i, names)
            for i in range(n_pools) for p in (fractions or protocol["pool"]["alpha_l_fractions_pilot"])
            for f in (feats or protocol["features"]["pilot"])]
    out = out or root_config.path(protocol["output_dir"]) / "pilot"
    started = time.time()
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(ctx,)) as ex:
        rows = [r for part in ex.map(run_pool, jobs) for r in part]
    out.mkdir(parents=True, exist_ok=True)
    (out / "rows.json").write_text(json.dumps(rows))
    path = root_config.path("configs/conformer_selection/protocol.toml")
    write_json(out / "manifest.json", {
        "stage": "A-pilot", "finished": utc_now(), "wall_seconds": round(time.time() - started, 1), "n_pools": n_pools,
        "protocol_sha256": sha256(path), "thinning_stride_frames": ctx["stride"], "git": git_state(root_config.ROOT),
        "hardware": hardware(), "test_trajectory_read": False,
        "seed_set": [pp["seed_base"], pp["seed_base"] + n_pools - 1],
        "fractions": fractions or protocol["pool"]["alpha_l_fractions_pilot"], "features": feats or protocol["features"]["pilot"]})
    return out
