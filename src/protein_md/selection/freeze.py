"""Freeze record: SHA-256 of every input a confirmatory result depends on, written before the run and re-checked after it.

The work tree is not committed, so a Git HEAD alone cannot identify the code that ran; the per-file hashes do.
The test trajectory is never opened or hashed here: the artifact list is built from the train and dev splits only."""
import hashlib
import json
from pathlib import Path

from .. import config as root_config
from ..generative import config as gen_config
from ..provenance import git_state, hardware, package_versions, sha256, utc_now, write_json
from . import config as sel_config

FREEZE_PATH = root_config.path("experiments/conformer_selection/freeze_record.json")
SOURCE_GLOBS = ("src/protein_md/selection/*.py", "src/protein_md/generative/*.py", "src/protein_md/provenance.py",
                "src/protein_md/config.py", "pyproject.toml")
DOCUMENTS = ("experiments/conformer_selection/confirmatory_protocol.md", "experiments/conformer_selection/deviations.md")
BINDING = ("protocol", "documents", "reference_config", "sources", "seeds", "input_artifacts")


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(root_config.ROOT))
    except ValueError:  # a protocol copy outside the repository (tests)
        return str(path)


def input_trajectories(cfg: dict) -> list[Path]:
    """Files the confirmatory run reads: the train and dev trajectories and their metadata. Never the test split."""
    ref = cfg["reference"]
    paths = []
    for i in sorted(set(ref["train"]) | set(ref["dev"])):
        npz = root_config.path(cfg["reference"]["output_dir"]) / f"traj_{i:02d}.npz"  # as generative.reference, which needs OpenMM
        paths += [npz, npz.with_suffix(".json")]
    return paths


def seed_record(protocol: dict) -> dict:
    conf, pilot = protocol["confirmatory"], protocol["pilot"]
    pool_seeds = [conf["seed_base"] + i for i in range(conf["primary"]["n_pools"])]
    return {
        "confirmatory_seed_base": conf["seed_base"], "confirmatory_pool_seeds": [pool_seeds[0], pool_seeds[-1]],
        "confirmatory_pool_seeds_sha256": hashlib.sha256(json.dumps(pool_seeds).encode()).hexdigest(),
        "pilot_seed_base": pilot["seed_base"], "pilot_pool_seeds": [pilot["seed_base"], pilot["seed_base"] + pilot["n_pools"] - 1],
        "flow_seeds_per_pool": conf["flow_seeds"], "bootstrap_seed": protocol["statistics"]["bootstrap_seed"],
        "rule": "pool i draws with default_rng(seed_base + i); flow fit j of a pool seeded s uses 100 * s + j; "
                "the bootstrap of every contrast uses default_rng(bootstrap_seed)",
        "disjoint": not set(pool_seeds) & set(range(pilot["seed_base"], pilot["seed_base"] + 10**5))}


def collect(protocol: dict, protocol_path: Path = sel_config.DEFAULT_PROTOCOL) -> dict:
    cfg = gen_config.load(root_config.path(protocol["reference_config"]))
    sources = sorted(p for g in SOURCE_GLOBS for p in root_config.ROOT.glob(g))
    return {
        "created": utc_now(),
        "protocol": {"path": _rel(protocol_path), "sha256": sha256(protocol_path), "status": protocol["status"]},
        "documents": {d: sha256(root_config.path(d)) for d in DOCUMENTS},
        "reference_config": {protocol["reference_config"]: sha256(root_config.path(protocol["reference_config"]))},
        "sources": {_rel(p): sha256(p) for p in sources},
        "seeds": seed_record(protocol),
        "input_artifacts": {_rel(p): sha256(p) for p in input_trajectories(cfg)},
        "test_trajectory": {"index": cfg["reference"]["test"], "opened": False, "hashed": False,
                            "note": "excluded from every list above; read only by a separate `final` step, not implemented"},
        "git": {**git_state(root_config.ROOT), "note": "the work tree is uncommitted, so only the file hashes identify the code"},
        "environment": {"packages": package_versions(), "hardware": hardware()}}


def write(protocol: dict, path: Path = FREEZE_PATH, protocol_path: Path = sel_config.DEFAULT_PROTOCOL) -> dict:
    if protocol["status"] != "frozen":
        raise PermissionError("a freeze record describes a protocol with status = 'frozen'")
    record = collect(protocol, protocol_path)
    write_json(path, record)
    return record


def mismatches(record: dict, protocol: dict, protocol_path: Path = sel_config.DEFAULT_PROTOCOL) -> list[str]:
    """Binding entries that differ between a stored record and the files as they are now. Environment is informational."""
    now = collect(protocol, protocol_path)
    bad = []
    for section in BINDING:
        a, b = record.get(section, {}), now[section]
        if section in ("protocol", "seeds"):
            a, b = {k: v for k, v in a.items() if k != "path"}, {k: v for k, v in b.items() if k != "path"}
        for key in sorted(set(a) | set(b)):
            if a.get(key) != b.get(key):
                bad.append(f"{section}:{key}")
    return bad


def load(path: Path = FREEZE_PATH) -> dict:
    if not path.exists():
        raise PermissionError(f"no freeze record at {path}: write it with `confirmatory freeze` after setting status = 'frozen'")
    return json.loads(path.read_text())
