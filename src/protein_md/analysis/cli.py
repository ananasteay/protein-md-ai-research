import argparse
import copy
import json
import sys
import tomllib
from pathlib import Path

from .. import config
from ..gromacs.gmx import Gmx, GmxError

DEFAULT_CONFIG = config.path("configs/factor_xa/analysis.toml")


def expand_replica(cfg: dict, replica: int) -> dict:
    cfg = copy.deepcopy(cfg)
    for section, key in (("input", "topology"), ("input", "trajectory"), ("output", "dir")):
        cfg[section][key] = cfg[section][key].format(replica=replica)
    return cfg


def cmd_run(args, cfg) -> int:
    from . import pipeline

    record = pipeline.run(cfg)
    print(json.dumps(record["diagnostics"], indent=2))
    return 0


def cmd_ca_site(args, cfg) -> int:
    import mdtraj as md

    from ..provenance import sha256, write_json
    from . import ca_site, features

    inp = cfg["input"]
    top, traj = config.path(inp["topology"]), config.path(inp["trajectory"])
    t = features.normalize_residue_names(md.load(str(traj), top=str(top), stride=inp.get("stride", 1)))
    result = ca_site.analyze(t, cfg)
    result["inputs"] = {"topology": sha256(top), "trajectory": sha256(traj)}
    out = config.path(cfg["output"]["dir"]) / "ca_site.json"
    write_json(out, result)
    print(json.dumps({k: v for k, v in result.items() if k != "inputs"}, indent=2))
    return 0


def cmd_thermo(args, cfg) -> int:
    from . import thermo

    out = args.output or args.edr.with_suffix(".xvg")
    thermo.extract(Gmx(args.gmx), args.edr, args.terms, out)
    print(json.dumps(thermo.summarize(out, args.discard_fraction), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="protein-md analyze")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--gmx")
    p.add_argument("--replica", type=int, default=1, help="fills {replica} in the config paths")
    sub = p.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--replica", type=int, default=argparse.SUPPRESS, help="accepted after the subcommand too")
    sub.add_parser("run", parents=[common], help="structural diagnostics, features, PCA/K-means selection and random baseline").set_defaults(func=cmd_run)
    sub.add_parser("ca-site", parents=[common], help="Ca2+ coordination stability: ligand distances, first-shell water count and exchange").set_defaults(func=cmd_ca_site)
    t = sub.add_parser("thermo", parents=[common], help="extract and summarise energy terms from a GROMACS .edr")
    t.add_argument("edr", type=Path)
    t.add_argument("--terms", nargs="+", default=["Potential", "Temperature", "Pressure", "Density"])
    t.add_argument("--output", type=Path)
    t.add_argument("--discard-fraction", type=float, default=0.0)
    t.set_defaults(func=cmd_thermo)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        with open(args.config, "rb") as f:
            cfg = tomllib.load(f)
        return args.func(args, expand_replica(cfg, args.replica))
    except (GmxError, RuntimeError, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
