import argparse
import json
import os
import sys
from pathlib import Path

from .. import config
from ..provenance import git_state, hardware, package_versions, sha256, utc_now, write_json
from . import stages, system
from .benchmark import best_ntomp, run_benchmark
from .config import DEFAULT_PROTOCOL, load_protocol
from .gmx import Gmx, GmxError

MANIFEST = config.path("experiments/factor_xa/manifest.json")


def cmd_env(args, cfg) -> int:
    info = {"recorded": utc_now(), "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
            "gmx": Gmx(args.gmx).version(), "packages": package_versions(), "hardware": hardware(),
            "git": git_state(config.ROOT)}
    write_json(stages.record_dir(cfg) / "environment.json", info)
    print(json.dumps(info, indent=2))
    return 0


def cmd_verify_inputs(args, cfg) -> int:
    manifest = json.loads(MANIFEST.read_text())
    current = {rel: sha256(config.path(rel)) for rel in manifest["inputs"]}
    if args.update:
        manifest["inputs"] = current
        write_json(MANIFEST, manifest)
        print("manifest updated")
        return 0
    bad = [rel for rel, digest in manifest["inputs"].items() if current[rel] != digest]
    for rel in bad:
        print(f"MISMATCH {rel}")
    print("inputs match manifest" if not bad else f"{len(bad)} input(s) differ from manifest")
    return 1 if bad else 0


def cmd_prepare(args, cfg) -> int:
    sysdir = system.prepare(cfg, Gmx(args.gmx), force=args.force)
    print(f"system written to {sysdir}")
    return 0


def cmd_benchmark(args, cfg) -> int:
    ntomps = args.ntomp or [n for n in (4, 6, 8, 10, 12) if n <= (os.cpu_count() or 1)]
    record = run_benchmark(cfg, Gmx(args.gmx), ntomps, args.nsteps, args.stage)
    print(f"best ntomp: {record['best_ntomp']}")
    return 0


def cmd_run(args, cfg) -> int:
    ntomp = args.ntomp or best_ntomp(cfg)
    return 0 if stages.run_stage(cfg, Gmx(args.gmx), args.stage, ntomp, args.restart) else 1


def cmd_status(args, cfg) -> int:
    for name in cfg["stages"]:
        sd = stages.stage_dir(cfg, name)
        if stages.is_complete(cfg, name):
            state = "complete"
        elif (sd / f"{name}.cpt").exists():
            state = "resumable (checkpoint present)"
        elif sd.exists():
            state = "started"
        else:
            state = "pending"
        print(f"{name:4s} {state}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="protein-md")
    p.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    p.add_argument("--gmx", help="path to gmx (default: $GMX or PATH)")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("env").set_defaults(func=cmd_env)
    sub.add_parser("status").set_defaults(func=cmd_status)

    v = sub.add_parser("verify-inputs")
    v.add_argument("--update", action="store_true")
    v.set_defaults(func=cmd_verify_inputs)

    pr = sub.add_parser("prepare")
    pr.add_argument("--force", action="store_true", help="archive an existing system directory and rebuild")
    pr.set_defaults(func=cmd_prepare)

    b = sub.add_parser("benchmark")
    b.add_argument("--ntomp", type=int, nargs="+")
    b.add_argument("--nsteps", type=int, default=5000)
    b.add_argument("--stage", default="nvt")
    b.set_defaults(func=cmd_benchmark)

    r = sub.add_parser("run")
    r.add_argument("stage", choices=["em", "nvt", "npt", "md"])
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
