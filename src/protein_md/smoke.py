import argparse
import contextlib
import copy
import io
import json
import shutil
import tempfile
import time
from pathlib import Path

from . import config
from .provenance import package_versions, sha256

ARTIFACTS = "experiments/alanine_dipeptide/artifacts.json"


def _check(name, fn) -> bool:
    t0 = time.time()
    try:
        detail = fn()
    except Exception as exc:
        print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
        return False
    print(f"ok    {name}{': ' + detail if detail else ''}  [{time.time() - t0:.1f} s]")
    return True


def _module(name):
    try:
        __import__(name)
    except ImportError:
        return False
    return True


def tiny_config(tmp: Path) -> dict:
    from .generative.config import load

    cfg = copy.deepcopy(load())
    cfg["reference"].update(output_dir=str(tmp / "reference"), n_trajectories=3, equilibration_ps=2, production_ps=20,
                            save_interval_ps=0.25, train=[0], dev=[1], test=[2])
    cfg["model"].update(n_layers=2, hidden=32)
    cfg["train"].update(output_dir=str(tmp / "train"))
    cfg["train"]["nll"].update(epochs=3, patience=3)
    return cfg


def smoke_bg() -> bool:
    import numpy as np
    import torch

    from .generative import data, evaluate, reference, reweighting, train
    from .generative.energy import OpenMMEnergy

    with tempfile.TemporaryDirectory() as d:
        cfg, state = tiny_config(Path(d)), {}

        def make_reference():
            reference.run_many(cfg, [0, 1, 2], 3)
            return f"3 trajectories, {np.load(reference.trajectory_path(cfg, 0))['xyz'].shape[0]} frames each"

        def coordinates():
            zmat, state["top"] = data.zmatrix_for(cfg)
            state["zmat"], state["split"] = zmat, {k: data.load_split(cfg, k) for k in ("train", "dev")}
            x = state["split"]["train"].xyz
            ic = data.InternalCoordinates(zmat)
            back = ic.to_cartesian(ic.to_internal(x))
            err = (torch.cdist(back, back) - torch.cdist(x, x)).abs().max().item()
            assert err < 1e-6, f"interatomic distances change by {err:.1e} nm in the round trip"
            return f"interatomic distances preserved to {err:.1e} nm"

        def energies():
            state["energy"] = en = OpenMMEnergy(cfg)
            sp = state["split"]["train"]
            diff = np.abs(en.potential(sp.xyz[:20].numpy()) - sp.potential[:20].numpy()).max()
            assert diff < 0.1, f"evaluator vs MD potential differ by {diff:.3f} kJ/mol"
            return f"evaluator matches MD potential to {diff:.4f} kJ/mol"

        def training():
            zmat, split = state["zmat"], state["split"]
            tr, dev = (data.internal_of(split[k].xyz, zmat) for k in ("train", "dev"))
            with contextlib.redirect_stdout(io.StringIO()):
                best = train.fit_nll(cfg, train.build_model(cfg, zmat, tr), tr, dev)
            state["model"] = train.load_model(cfg, best)
            return f"NLL on dev {train.nll(state['model'], dev):.1f} nats after 3 epochs"

        def sampling():
            s = evaluate.draw_samples(state["model"], state["energy"], 500, 500, 0)
            ok = s.valid & np.isfinite(s.log_w)
            assert ok.any(), "no valid samples"
            return f"{ok.sum()}/500 valid, ESS {reweighting.effective_sample_size(s.log_w[ok]):.1f} (untrained-quality flow)"

        steps = [("reference MD (3 x 20 ps, OpenMM CPU)", make_reference), ("internal-coordinate round trip", coordinates),
                 ("OpenMM energy evaluator", energies), ("flow training (3 epochs)", training),
                 ("sampling and reweighting", sampling)]
        results = []
        for name, fn in steps:
            results.append(_check(name, fn))
            if not results[-1]:
                break
        return all(results) and len(results) == len(steps)


def smoke_gromacs() -> bool:
    from .gromacs.gmx import Gmx
    from .gromacs.cli import MANIFEST

    def manifest():
        m = json.loads(MANIFEST.read_text())
        bad = [rel for rel, h in m["inputs"].items() if sha256(config.path(rel)) != h]
        assert not bad, f"inputs differ from manifest: {bad}"
        return f"{len(m['inputs'])} inputs match the manifest"

    return all([_check("gmx binary", lambda: f"GROMACS {Gmx().version()}"), _check("Factor Xa input hashes", manifest)])


def artifact_status() -> None:
    manifest = json.loads(config.path(ARTIFACTS).read_text())
    groups = {"reference trajectories": "reference/", "pretrained checkpoints and logs": "train/"}
    print("cached artifacts (Linux x86-64 CPU run; hashes in experiments/alanine_dipeptide/artifacts.json):")
    for label, key in groups.items():
        states = {}
        for rel, meta in manifest["files"].items():
            if key in rel:
                p = config.path(rel)
                state = "missing" if not p.is_file() else "ok" if sha256(p) == meta["sha256"] else "different"
                states[state] = states.get(state, 0) + 1
        print(f"  {label}: " + ", ".join(f"{n} {k}" for k, n in sorted(states.items())))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="protein-md smoke", description="installation check; no cached artifacts needed")
    ap.add_argument("part", nargs="?", choices=["auto", "bg", "gromacs"], default="auto",
                    help="auto runs every part whose dependencies are installed")
    args = ap.parse_args(argv)
    config.require_checkout()
    t0 = time.time()
    print("packages:", {k: v for k, v in package_versions().items() if v})
    ok = []
    if args.part in ("auto", "bg"):
        if _module("torch") and _module("openmm"):
            ok.append(smoke_bg())
        elif args.part == "bg":
            print("FAIL  torch/openmm not installed; activate bg-research")
            ok.append(False)
        else:
            print("skip  Boltzmann generator part: torch/openmm not installed")
    if args.part in ("auto", "gromacs"):
        if shutil.which("gmx") or args.part == "gromacs":
            ok.append(smoke_gromacs())
        else:
            print("skip  GROMACS part: gmx not on PATH")
    if args.part != "gromacs" and config.path(ARTIFACTS).is_file():
        artifact_status()
    print(f"SMOKE {'PASSED' if ok and all(ok) else 'FAILED' if ok else 'NOTHING TO RUN'} ({time.time() - t0:.0f} s)")
    return 0 if ok and all(ok) else 1
