import json
import time

from .. import config
from .gmx import Gmx
from ..provenance import git_state, hardware, utc_now, write_json
from .stages import grompp_args, parse_ns_per_day, record_dir, rendered_mdp, require_ready, run_dir


def best_ntomp(cfg: dict) -> int:
    files = sorted((record_dir(cfg) / "benchmarks").glob("*.json"))
    if not files:
        raise FileNotFoundError("no benchmark found; run `benchmark` or pass --ntomp")
    return json.loads(files[-1].read_text())["best_ntomp"]


def run_benchmark(cfg: dict, gmx: Gmx, ntomps: list[int], nsteps: int, stage: str, replica: int = 1) -> dict:
    require_ready(cfg, stage, replica)
    work = run_dir(cfg) / "benchmark"
    work.mkdir(parents=True, exist_ok=True)
    tpr = work / "bench.tpr"
    mdp_file = work / f"{stage}.mdp"
    mdp_file.write_text(rendered_mdp(cfg, stage, replica))
    gmx.run(grompp_args(cfg, stage, tpr, replica, mdp_file), work, work / "grompp.log")

    results = []
    for n in ntomps:
        wd = work / f"ntomp{n}"
        wd.mkdir(exist_ok=True)
        t0 = time.monotonic()
        rc, _ = gmx.mdrun(["-s", tpr, "-deffnm", "bench", "-nsteps", nsteps, "-resethway", "-noconfout",
                           "-ntmpi", 1, "-ntomp", n], wd, wd / "mdrun.out")
        log = wd / "bench.log"
        ns_day = parse_ns_per_day(log.read_text(errors="replace")) if log.exists() else None
        results.append({"ntomp": n, "returncode": rc, "ns_per_day": ns_day,
                        "wall_seconds": round(time.monotonic() - t0, 1)})
        print(f"ntomp={n}: {ns_day} ns/day")

    valid = [r for r in results if r["returncode"] == 0 and r["ns_per_day"]]
    if not valid:
        raise RuntimeError(f"all benchmark runs failed; see {work}")
    best = max(valid, key=lambda r: r["ns_per_day"])
    record = {"stage": stage, "replica_used_for_inputs": replica, "nsteps": nsteps, "results": results, "best_ntomp": best["ntomp"],
              "gmx": gmx.version(), "git": git_state(config.ROOT), "hardware": hardware()}
    write_json(record_dir(cfg) / "benchmarks" / f"{utc_now()}.json", record)
    return record
