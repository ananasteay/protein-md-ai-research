import argparse
import json
import os
import sys
from pathlib import Path

from .. import config
from ..provenance import git_state, hardware, package_versions, sha256, utc_now, write_json
from . import mdp, stages, system
from .benchmark import best_ntomp, run_benchmark
from .config import DEFAULT_PROTOCOL, load_protocol
from .gmx import Gmx, GmxError


def cmd_env(args, cfg) -> int:
    info = {"recorded": utc_now(), "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
            "gmx": Gmx(args.gmx).version(), "packages": package_versions(), "hardware": hardware(),
            "git": git_state(config.ROOT)}
    write_json(stages.record_dir(cfg) / "environment.json", info)
    print(json.dumps(info, indent=2))
    return 0


def cmd_verify_inputs(args, cfg) -> int:
    path = stages.record_dir(cfg) / "manifest.json"
    manifest = json.loads(path.read_text())
    current = {rel: sha256(config.path(rel)) for rel in manifest["inputs"]}
    protocol = stages.protocol_digest(cfg)
    if args.update:
        manifest["inputs"] = current
        manifest["protocol_digest"] = protocol
        write_json(path, manifest)
        print("manifest updated")
        return 0
    bad = [rel for rel, digest in manifest["inputs"].items() if current[rel] != digest]
    if manifest.get("protocol_digest") != protocol:
        bad.append("protocol (excluding the approval flag)")
    for rel in bad:
        print(f"MISMATCH {rel}")
    print("inputs match manifest" if not bad else f"{len(bad)} input(s) differ from manifest")
    return 1 if bad else 0


def cmd_prepare(args, cfg) -> int:
    sysdir = system.prepare(cfg, Gmx(args.gmx), force=args.force)
    print(f"system written to {sysdir}")
    return 0


def cmd_validate_mdp(args, cfg) -> int:
    names = list(cfg["stages"])
    problems = mdp.validate({n: stages.source_params(cfg, n) for n in names},
                            {n: bool(cfg["stages"][n].get("restrain")) for n in names},
                            tuple(cfg["system"]["thermostat_groups"]))
    for line in problems:
        print(f"PROBLEM {line}")
    print("mdp parameters consistent" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


def cmd_check_groups(args, cfg) -> int:
    sysdir = config.path(cfg["system"]["output_dir"])
    sc = cfg["system"]
    ions = {res for res, rule in sc["hetatm"].items() if rule == "keep"}
    print(json.dumps(system.check_thermostat_groups(sysdir, Gmx(args.gmx), tuple(sc["thermostat_groups"]), ions), indent=2))
    return 0


def cmd_check_system(args, cfg) -> int:
    stages.require_validated_system(cfg, Gmx(args.gmx))
    sc = cfg["system"]
    sysdir = config.path(sc["output_dir"])
    protein = [l for l in (sysdir / "protein.pdb").read_text().splitlines() if l.startswith(("ATOM", "HETATM"))]
    disulfides = system.expected_disulfides(config.path(sc["source_pdb"]), sc["chains"])
    for tpr in [sysdir / "final.tpr", *args.tpr]:
        print(tpr, system.check_compiled(tpr, Gmx(args.gmx), protein, disulfides, sc["force_field"]))
    return 0


def cmd_benchmark(args, cfg) -> int:
    ntomps = args.ntomp or [n for n in (4, 6, 8, 10, 12) if n <= (os.cpu_count() or 1)]
    record = run_benchmark(cfg, Gmx(args.gmx), ntomps, args.nsteps, args.stage, args.replica)
    print(f"best ntomp: {record['best_ntomp']}")
    return 0


def cmd_run(args, cfg) -> int:
    if not stages.is_shared(cfg, args.stage) and args.replica is None:
        raise ValueError(f"stage {args.stage!r} is per-replica; pass --replica {{{','.join(map(str, stages.replica_ids(cfg)))}}}")
    ntomp = args.ntomp or best_ntomp(cfg)
    return 0 if stages.run_stage(cfg, Gmx(args.gmx), args.stage, ntomp, args.restart, args.replica, args.length_ns) else 1


def stage_state(cfg, name, replica) -> str:
    sd = stages.stage_dir(cfg, name, replica)
    if stages.is_complete(cfg, name, replica):
        return "complete"
    if (sd / f"{name}.cpt").exists():
        return "resumable (checkpoint present)"
    return "started" if sd.exists() else "pending"


def cmd_status(args, cfg) -> int:
    for name in cfg["stages"]:
        if stages.is_shared(cfg, name):
            print(f"shared  {name:4s} {stage_state(cfg, name, None)}")
    for r in args.replica and [args.replica] or stages.replica_ids(cfg):
        seed = stages.gen_seed(cfg, r)
        print(f"replica {r} (gen_seed {seed})")
        for name in cfg["stages"]:
            if not stages.is_shared(cfg, name):
                print(f"  {name:4s} {stage_state(cfg, name, r)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="protein-md")
    p.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    p.add_argument("--gmx", help="path to gmx (default: $GMX or PATH)")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("env").set_defaults(func=cmd_env)
    st = sub.add_parser("status")
    st.add_argument("--replica", type=int)
    st.set_defaults(func=cmd_status)

    sub.add_parser("validate-mdp", help="check thermostat groups, CHARMM settings and stage consistency of the MDPs").set_defaults(func=cmd_validate_mdp)
    sub.add_parser("check-groups", help="check the thermostat index groups of the built system").set_defaults(func=cmd_check_groups)

    v = sub.add_parser("verify-inputs")
    v.add_argument("--update", action="store_true")
    v.set_defaults(func=cmd_verify_inputs)

    cs = sub.add_parser("check-system", help="re-verify the validated topology, its included files and the compiled disulfides of run inputs")
    cs.add_argument("--tpr", type=Path, nargs="*", default=[])
    cs.set_defaults(func=cmd_check_system)

    pr = sub.add_parser("prepare")
    pr.add_argument("--force", action="store_true", help="archive an existing system directory and rebuild")
    pr.set_defaults(func=cmd_prepare)

    b = sub.add_parser("benchmark")
    b.add_argument("--ntomp", type=int, nargs="+")
    b.add_argument("--nsteps", type=int, default=5000)
    b.add_argument("--stage", default="nvt")
    b.add_argument("--replica", type=int, default=1, help="replica whose inputs seed the benchmark tpr (throughput only)")
    b.set_defaults(func=cmd_benchmark)

    r = sub.add_parser("run")
    r.add_argument("stage", choices=["em", "nvt", "npt", "md"])
    r.add_argument("--replica", type=int, help="replica id from [replicas]; required except for the shared em stage")
    r.add_argument("--length-ns", type=float, help="production length (md stage only); part of the input digest")
    r.add_argument("--ntomp", type=int, help="default: best value from the latest benchmark")
    r.add_argument("--restart", action="store_true", help="archive the stage directory and start over")
    r.set_defaults(func=cmd_run)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args, load_protocol(args.protocol))
    except (GmxError, RuntimeError, PermissionError, FileNotFoundError, FileExistsError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
