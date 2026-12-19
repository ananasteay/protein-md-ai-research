import copy
import hashlib
import json
import re
import time
from pathlib import Path

from .. import config
from . import mdp, system
from .gmx import Gmx
from ..provenance import git_state, hardware, sha256, utc_now, write_json

EM_CONVERGED = re.compile(r"converged to Fmax < (\S+) in (\d+) steps")
PERFORMANCE = re.compile(r"^Performance:\s+(\S+)\s+\S+", re.M)


def parse_ns_per_day(log_text: str) -> float | None:
    m = PERFORMANCE.search(log_text)
    return float(m.group(1)) if m else None


def run_dir(cfg: dict) -> Path:
    return config.path(cfg["run"]["output_dir"])


def is_shared(cfg: dict, name: str) -> bool:
    return bool(cfg["stages"][name].get("shared"))


def replica_ids(cfg: dict) -> list[int]:
    return list(range(1, len(cfg["replicas"]["gen_seeds"]) + 1))


def replica_dir(cfg: dict, replica: int) -> Path:
    if replica not in replica_ids(cfg):
        raise ValueError(f"replica {replica} is not defined; protocol has {replica_ids(cfg)}")
    return run_dir(cfg) / "replicas" / f"r{replica:02d}"


def stage_dir(cfg: dict, name: str, replica: int | None = None) -> Path:
    if is_shared(cfg, name):
        return run_dir(cfg) / name
    if replica is None:
        raise ValueError(f"stage {name!r} is per-replica; pass --replica")
    return replica_dir(cfg, replica) / name


def record_dir(cfg: dict) -> Path:
    return config.path(cfg["run"].get("records_dir", "experiments/factor_xa"))


def is_complete(cfg: dict, name: str, replica: int | None = None) -> bool:
    return (stage_dir(cfg, name, replica) / "complete.json").exists()


def gen_seed(cfg: dict, replica: int) -> int:
    replica_dir(cfg, replica)
    return int(cfg["replicas"]["gen_seeds"][replica - 1])


def ld_seed(cfg: dict, replica: int, name: str) -> int:
    """Thermostat noise seed per (replica, stage): a hash of the recorded velocity seed, so one number reproduces both."""
    digest = hashlib.sha256(f"{gen_seed(cfg, replica)}:{name}".encode()).hexdigest()
    return 1 + int(digest[:8], 16) % (2**31 - 2)


def source_params(cfg: dict, name: str) -> dict[str, str]:
    return mdp.parse(config.path(cfg["stages"][name]["mdp"]).read_text())


def stage_overrides(cfg: dict, name: str, replica: int | None, length_ns: float | None = None) -> dict:
    params, overrides = source_params(cfg, name), {}
    if params.get("integrator") != "steep":
        overrides["ld_seed"] = ld_seed(cfg, replica, name)
        overrides["gen_seed"] = gen_seed(cfg, replica)  # only used where gen_vel = yes; recorded everywhere so no stage keeps a random -1
    if length_ns is not None:
        if not cfg["stages"][name].get("production"):
            raise ValueError(f"--length-ns applies to the production stage only, not {name!r}")
        overrides["nsteps"] = mdp.nsteps_for_length(params, length_ns)
    return overrides


def rendered_mdp(cfg: dict, name: str, replica: int | None, length_ns: float | None = None) -> str:
    text = config.path(cfg["stages"][name]["mdp"]).read_text()
    overrides = stage_overrides(cfg, name, replica, length_ns)
    return mdp.render(text, overrides) if overrides else text


def stage_inputs(cfg: dict, name: str, replica: int | None = None) -> dict[str, Path]:
    st = cfg["stages"][name]
    sysdir = config.path(cfg["system"]["output_dir"])
    prev = st.get("after")
    coords = stage_dir(cfg, prev, replica) / f"{prev}.gro" if prev else sysdir / "solv_ions.gro"
    inputs = {"mdp": config.path(st["mdp"]), "top": sysdir / "topol.top", "coords": coords}
    if st.get("restrain"):
        inputs["restraint_ref"] = coords
    if src := st.get("checkpoint_from"):
        inputs["checkpoint"] = stage_dir(cfg, src, replica) / f"{src}.cpt"
    return inputs


def inputs_digest(cfg: dict, inputs: dict[str, Path], mdp_text: str = "") -> str:
    h = hashlib.sha256()
    itps = sorted(config.path(cfg["system"]["output_dir"]).glob("*.itp"))
    for p in [*inputs.values(), *itps]:
        h.update(sha256(p).encode())
    h.update(hashlib.sha256(mdp_text.encode()).hexdigest().encode())
    return h.hexdigest()


def grompp_args(cfg: dict, name: str, tpr: Path, replica: int | None = None, mdp_file: Path | None = None) -> list:
    i = stage_inputs(cfg, name, replica)
    args = ["grompp", "-f", mdp_file or i["mdp"], "-c", i["coords"], "-p", i["top"], "-o", tpr, "-maxwarn", "0"]
    if "restraint_ref" in i:
        args += ["-r", i["restraint_ref"]]
    if "checkpoint" in i:
        args += ["-t", i["checkpoint"]]
    return args


def protocol_digest(cfg: dict) -> str:
    """Hash of everything that defines the simulation; the approval flag is excluded so approving does not invalidate replicas."""
    pub = copy.deepcopy(cfg)
    pub["system"].pop("approved", None)
    pub["run"].pop("output_dir", None)
    pub["run"].pop("records_dir", None)
    return hashlib.sha256(json.dumps(pub, sort_keys=True).encode()).hexdigest()


def ensure_replica(cfg: dict, gmx: Gmx, replica: int) -> dict:
    """Create replica.json on first use; on later use refuse to continue if seeds, protocol or system changed."""
    path = replica_dir(cfg, replica) / "replica.json"
    system_json = config.path(cfg["system"]["output_dir"]) / "system.json"
    expected = {
        "replica": replica,
        "gen_seed": gen_seed(cfg, replica),
        "ld_seeds": {n: ld_seed(cfg, replica, n) for n in cfg["stages"]
                     if not is_shared(cfg, n) and source_params(cfg, n).get("integrator") != "steep"},
        "protocol_sha256": protocol_digest(cfg),
        "system_json_sha256": sha256(system_json) if system_json.exists() else None,
    }
    if path.exists():
        found = json.loads(path.read_text())
        changed = [k for k, v in expected.items() if found.get(k) != v]
        if changed:
            raise RuntimeError(f"replica {replica}: {changed} differ from {path}; use a new replica id or archive the replica directory")
        return found
    record = {**expected, "created": utc_now(), "gmx": gmx.version(), "git": git_state(config.ROOT), "hardware": hardware()}
    write_json(path, record)
    return record


def require_ready(cfg: dict, name: str, replica: int | None = None) -> dict[str, Path]:
    prev = cfg["stages"][name].get("after")
    if prev and not is_complete(cfg, prev, replica):
        raise RuntimeError(f"stage {prev!r} must complete before {name!r}")
    inputs = stage_inputs(cfg, name, replica)
    missing = [str(p) for p in inputs.values() if not p.exists()]
    if missing:
        hint = "run `prepare` first" if any("system" in m for m in missing) else "missing stage output"
        raise FileNotFoundError(f"{hint}: {missing}")
    return inputs


def require_validated_system(cfg: dict, gmx: Gmx) -> None:
    """Refuse to run on a system that was not built by `prepare` with its checks, or whose topology or any included file changed since."""
    sysdir = config.path(cfg["system"]["output_dir"])
    info = json.loads((sysdir / "system.json").read_text())
    missing = [k for k in ("topology_checks", "charge", "calcium_ligand_distances_nm", "compiled_topology", "topology_dependencies") if k not in info]
    if missing:
        raise RuntimeError(f"system.json lacks {missing}: the system predates the topology checks; rebuild it with `prepare`")
    if system.topology_fingerprint(sysdir / "topol.top") != info["topology_fingerprint"]:
        raise RuntimeError("topol.top changed after `prepare` validated it")
    changed = {k for k, v in system.topology_dependencies(sysdir, gmx).items() if info["topology_dependencies"].get(k) != v}
    if changed:
        raise RuntimeError(f"included topology files changed after `prepare`: {sorted(changed)}")


def run_stage(cfg: dict, gmx: Gmx, name: str, ntomp: int, restart: bool = False,
              replica: int | None = None, length_ns: float | None = None) -> bool:
    if not cfg["system"]["approved"]:
        raise PermissionError("[system].approved is false in the protocol; resolve docs/factor_xa_preparation.md first")
    sd = stage_dir(cfg, name, replica)
    if is_complete(cfg, name, replica):
        print(f"{name}: already complete")
        return True
    inputs = require_ready(cfg, name, replica)
    if not is_shared(cfg, name):
        ensure_replica(cfg, gmx, replica)
    mdp_text = rendered_mdp(cfg, name, replica, length_ns)
    overrides = stage_overrides(cfg, name, replica, length_ns)
    digest = inputs_digest(cfg, inputs, mdp_text)

    if restart and sd.exists():
        sd.rename(sd.with_name(f"{name}.attempt-{utc_now()}"))
    sd.mkdir(parents=True, exist_ok=True)
    state = sd / "inputs.json"
    if not state.exists():
        require_validated_system(cfg, gmx)
    if state.exists() and json.loads(state.read_text())["digest"] != digest:
        raise RuntimeError(f"{name}: inputs changed since this stage started; rerun with --restart "
                           "(the previous attempt is archived, not deleted)")

    tpr, cpt = sd / f"{name}.tpr", sd / f"{name}.cpt"
    mdp_file = sd / f"{name}.mdp"
    if not tpr.exists():
        if cpt.exists():
            raise RuntimeError(f"{name}: checkpoint without tpr in {sd}; rerun with --restart")
        mdp_file.write_text(mdp_text)
        gmx.run(grompp_args(cfg, name, tpr, replica, mdp_file), sd, sd / "grompp.log")
        write_json(state, {"digest": digest, "overrides": overrides, "mdp_sha256": sha256(mdp_file), "replica": replica,
                           "inputs": {k: sha256(v) for k, v in inputs.items()}})

    resumed = cpt.exists()
    cpt_start = sha256(cpt) if resumed else None
    args = ["-deffnm", name, "-ntmpi", 1, "-ntomp", ntomp, "-cpt", cfg["run"]["checkpoint_minutes"]]
    if resumed:
        args += ["-cpi", cpt.name]
    started, t0 = utc_now(), time.monotonic()
    returncode, interrupted = gmx.mdrun(args, sd, sd / "mdrun.out")
    wall = time.monotonic() - t0

    log = sd / f"{name}.log"
    log_text = log.read_text(errors="replace") if log.exists() else ""
    grompp_log = sd / "grompp.log"
    converged = bool(EM_CONVERGED.search(log_text)) if name == "em" else True
    success = (returncode == 0 and "Finished mdrun" in log_text and converged
               and (sd / f"{name}.gro").exists())
    record = {
        "stage": name, "replica": None if is_shared(cfg, name) else replica, "started": started,
        "wall_seconds": round(wall, 1), "ntomp": ntomp,
        "returncode": returncode, "interrupted": interrupted, "success": success,
        "resumed_from_checkpoint": resumed, "checkpoint_sha256_at_start": cpt_start,
        "seeds": {k: v for k, v in overrides.items() if k.endswith("_seed")},
        "nsteps_override": overrides.get("nsteps"), "mdp_sha256": sha256(mdp_file),
        "thermostat_dof": mdp.coupling_groups(grompp_log.read_text(errors="replace")) if grompp_log.exists() else {},
        "ns_per_day": parse_ns_per_day(log_text), "gmx": gmx.version(),
        "inputs": {k: sha256(v) for k, v in inputs.items()},
        "git": git_state(config.ROOT), "hardware": hardware(),
    }
    tag = name if is_shared(cfg, name) else f"{name}-r{replica:02d}"
    path, n = record_dir(cfg) / "runs" / f"{started}-{tag}.json", 1
    while path.exists():
        n += 1
        path = path.with_name(f"{started}-{tag}-{n}.json")
    write_json(path, record)
    if success:
        outputs = {p.name: sha256(p) for p in sd.glob(f"{name}.*") if p.suffix in (".gro", ".cpt", ".edr", ".xtc")}
        write_json(sd / "complete.json", {**record, "outputs": outputs})
    elif interrupted:
        print(f"{name}: interrupted; rerun the same command to resume from the last checkpoint")
    else:
        print(f"{name}: failed (exit {returncode}, converged={converged}); see {sd / 'mdrun.out'} and {log}")
    return success
