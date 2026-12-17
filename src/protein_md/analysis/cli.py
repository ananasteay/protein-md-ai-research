import argparse
import json
import sys
import tomllib
from pathlib import Path

from .. import config
from ..gromacs.gmx import Gmx, GmxError

DEFAULT_CONFIG = config.path("configs/factor_xa/analysis.toml")


def cmd_run(args, cfg) -> int:
    from . import pipeline

    record = pipeline.run(cfg)
    print(json.dumps(record["diagnostics"], indent=2))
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
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("run", help="structural diagnostics, features, PCA/K-means selection and random baseline").set_defaults(func=cmd_run)
    t = sub.add_parser("thermo", help="extract and summarise energy terms from a GROMACS .edr")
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
        return args.func(args, cfg)
    except (GmxError, RuntimeError, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
