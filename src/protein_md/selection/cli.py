import argparse
import json
from pathlib import Path

from . import config


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="protein-md selection")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tally", help="alpha_L frames per reference trajectory")
    p = sub.add_parser("pilot", help="small G1 pilot on the dev trajectory (the test trajectory is not read)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--pools", type=int)
    p.add_argument("--fractions", type=float, nargs="+")
    p.add_argument("--features", nargs="+")
    p.add_argument("--out", type=Path)
    c = sub.add_parser("confirmatory", help="print the cell plan, or run it (refused unless the protocol is frozen)")
    c.add_argument("--plan", action="store_true", help="print cells, jobs and a time estimate; run nothing")
    c.add_argument("--workers", type=int, default=2)
    c.add_argument("--job-seconds", type=float, default=17.6, help="measured seconds per job, for the estimate")
    sub.add_parser("freeze", help="write the freeze record of hashes (requires status = 'frozen')")
    sub.add_parser("verify", help="list files that differ from the freeze record")
    a = sub.add_parser("analyze", help="the pre-specified confirmatory analysis of a finished run")
    a.add_argument("--rows", type=Path, help="directory with rows_*.json (default: results/.../confirmatory)")
    args = ap.parse_args(argv)
    protocol = config.load()
    if args.cmd == "confirmatory":
        from . import confirmatory

        if args.plan:
            cells = confirmatory.cells(protocol)
            print(json.dumps({"status": protocol["status"], "cells": cells, "jobs": sum(c["n_pools"] for c in cells),
                              "estimated_hours": round(confirmatory.estimate_hours(protocol, args.job_seconds, args.workers), 2)}, indent=1))
        else:
            print(confirmatory.run(protocol, args.workers))
        return 0
    if args.cmd in ("freeze", "verify"):
        from . import freeze

        if args.cmd == "freeze":
            record = freeze.write(protocol)
            print(json.dumps({"written": str(freeze.FREEZE_PATH), "protocol_sha256": record["protocol"]["sha256"],
                              "sources": len(record["sources"]), "input_artifacts": len(record["input_artifacts"])}, indent=1))
            return 0
        bad = freeze.mismatches(freeze.load(), protocol)
        print(json.dumps({"mismatches": bad}, indent=1))
        return 1 if bad else 0
    if args.cmd == "analyze":
        from . import confirmatory, freeze
        from .. import config as root_config
        from ..provenance import sha256

        rows = args.rows or root_config.path(protocol["output_dir"]) / "confirmatory"
        manifest = json.loads((rows / "manifest.json").read_text()) if (rows / "manifest.json").exists() else {}
        provenance = {"rows_sha256": {f.name: sha256(f) for f in sorted(rows.glob("rows_*.json"))},
                      "protocol_sha256": sha256(config.DEFAULT_PROTOCOL),
                      "freeze_record_sha256": sha256(freeze.FREEZE_PATH) if freeze.FREEZE_PATH.exists() else None,
                      "alpha_l_source": manifest.get("alpha_l_source"), "run_manifest_sha256": sha256(rows / "manifest.json") if manifest else None}
        result = confirmatory.analyze(confirmatory.load_per_pool(rows), protocol, provenance=provenance)
        (rows / "analysis.json").write_text(json.dumps(result, indent=1))
        print(json.dumps({"positive_criterion": result["positive_criterion"],
                          "equivalence": {k: v for k, v in result.items() if k.startswith("equivalence_flow")}}, indent=1))
        return 0
    from . import pool, study  # these import OpenMM, which md-research does not install

    if args.cmd == "tally":
        from ..generative import config as gc
        from ..generative import systems
        cfg = gc.load()
        _, top, _ = systems.build(cfg)
        tr = pool.load_trajectories(cfg, list(range(cfg["reference"]["n_trajectories"])), systems.backbone_torsions(top))
        print(json.dumps(pool.alpha_l_tally(tr, {k: cfg["reference"][k] for k in ("train", "dev", "test")}), indent=1))
    else:
        print(study.pilot(protocol, args.workers, args.pools, args.out, args.fractions, args.features))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
