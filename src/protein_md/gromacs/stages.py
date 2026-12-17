import hashlib
import json
import re
import time
from pathlib import Path

from .. import config
from .gmx import Gmx
from ..provenance import git_state, hardware, sha256, utc_now, write_json

EM_CONVERGED = re.compile(r"converged to Fmax < (\S+) in (\d+) steps")
PERFORMANCE = re.compile(r"^Performance:\s+(\S+)\s+\S+", re.M)


def parse_ns_per_day(log_text: str) -> float | None:
    m = PERFORMANCE.search(log_text)
    return float(m.group(1)) if m else None


def run_dir(cfg: dict) -> Path:
    return config.path(cfg["run"]["output_dir"])


def stage_dir(cfg: dict, name: str) -> Path:
    return run_dir(cfg) / name


def record_dir(cfg: dict) -> Path:
    return config.path("experiments/factor_xa")


def is_complete(cfg: dict, name: str) -> bool:
    return (stage_dir(cfg, name) / "complete.json").exists()


def stage_inputs(cfg: dict, name: str) -> dict[str, Path]:
    st = cfg["stages"][name]
    sysdir = config.path(cfg["system"]["output_dir"])
    prev = st.get("after")
    coords = stage_dir(cfg, prev) / f"{prev}.gro" if prev else sysdir / "solv_ions.gro"
    inputs = {"mdp": config.path(st["mdp"]), "top": sysdir / "topol.top", "coords": coords}
    if st.get("restrain"):
        inputs["restraint_ref"] = coords
    if src := st.get("checkpoint_from"):
        inputs["checkpoint"] = stage_dir(cfg, src) / f"{src}.cpt"
    return inputs


def inputs_digest(cfg: dict, inputs: dict[str, Path]) -> str:
    h = hashlib.sha256()
    itps = sorted(config.path(cfg["system"]["output_dir"]).glob("*.itp"))
    for p in [*inputs.values(), *itps]:
        h.update(sha256(p).encode())
    return h.hexdigest()


def grompp_args(cfg: dict, name: str, tpr: Path) -> list:
    i = stage_inputs(cfg, name)
    args = ["grompp", "-f", i["mdp"], "-c", i["coords"], "-p", i["top"], "-o", tpr, "-maxwarn", "0"]
    if "restraint_ref" in i:
        args += ["-r", i["restraint_ref"]]
    if "checkpoint" in i:
        args += ["-t", i["checkpoint"]]
    return args


def require_ready(cfg: dict, name: str) -> dict[str, Path]:
    prev = cfg["stages"][name].get("after")
    if prev and not is_complete(cfg, prev):
        raise RuntimeError(f"stage {prev!r} must complete before {name!r}")
    inputs = stage_inputs(cfg, name)
    missing = [str(p) for p in inputs.values() if not p.exists()]
    if missing:
        hint = "run `prepare` first" if any("system" in m for m in missing) else "missing stage output"
        raise FileNotFoundError(f"{hint}: {missing}")
    return inputs


def run_stage(cfg: dict, gmx: Gmx, name: str, ntomp: int, restart: bool = False) -> bool:
    if not cfg["system"]["approved"]:
        raise PermissionError("[system].approved is false in the protocol; resolve docs/factor_xa_preparation.md first")
    sd = stage_dir(cfg, name)
    if is_complete(cfg, name):
        print(f"{name}: already complete")
        return True
    inputs = require_ready(cfg, name)
    digest = inputs_digest(cfg, inputs)

    if restart and sd.exists():
        sd.rename(sd.with_name(f"{name}.attempt-{utc_now()}"))
    sd.mkdir(parents=True, exist_ok=True)
    state = sd / "inputs.json"
    if state.exists() and json.loads(state.read_text())["digest"] != digest:
        raise RuntimeError(f"{name}: inputs changed since this stage started; rerun with --restart "
                           "(the previous attempt is archived, not deleted)")

    tpr, cpt = sd / f"{name}.tpr", sd / f"{name}.cpt"
    if not tpr.exists():
        if cpt.exists():
            raise RuntimeError(f"{name}: checkpoint without tpr in {sd}; rerun with --restart")
        gmx.run(grompp_args(cfg, name, tpr), sd, sd / "grompp.log")
        write_json(state, {"digest": digest, "inputs": {k: sha256(v) for k, v in inputs.items()}})

    args = ["-deffnm", name, "-ntmpi", 1, "-ntomp", ntomp, "-cpt", cfg["run"]["checkpoint_minutes"]]
    if cpt.exists():
        args += ["-cpi", cpt.name]
    started, t0 = utc_now(), time.monotonic()
    returncode, interrupted = gmx.mdrun(args, sd, sd / "mdrun.out")
    wall = time.monotonic() - t0

    log = sd / f"{name}.log"
    log_text = log.read_text(errors="replace") if log.exists() else ""
    converged = bool(EM_CONVERGED.search(log_text)) if name == "em" else True
    success = (returncode == 0 and "Finished mdrun" in log_text and converged
               and (sd / f"{name}.gro").exists())
    record = {
        "stage": name, "started": started, "wall_seconds": round(wall, 1), "ntomp": ntomp,
        "returncode": returncode, "interrupted": interrupted, "success": success,
        "ns_per_day": parse_ns_per_day(log_text), "gmx": gmx.version(),
        "inputs": {k: sha256(v) for k, v in inputs.items()},
        "git": git_state(config.ROOT), "hardware": hardware(),
    }
    write_json(record_dir(cfg) / "runs" / f"{started}-{name}.json", record)
    if success:
        outputs = {p.name: sha256(p) for p in sd.glob(f"{name}.*") if p.suffix in (".gro", ".cpt", ".edr", ".xtc")}
        write_json(sd / "complete.json", {**record, "outputs": outputs})
    elif interrupted:
        print(f"{name}: interrupted; rerun the same command to resume from the last checkpoint")
    else:
        print(f"{name}: failed (exit {returncode}, converged={converged}); see {sd / 'mdrun.out'} and {log}")
    return success
