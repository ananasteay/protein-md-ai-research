import copy
import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from . import config
from .generative import reference
from .generative.config import load
from .provenance import git_state, hardware, package_versions, sha256, utc_now

NOTEBOOK_RESULTS = "results/notebooks/alanine_dipeptide"
RC_PARAMS = {"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
             "axes.spines.right": False}


def load_config(relative: str = "configs/alanine_dipeptide/experiment.toml", **train_overrides) -> dict:
    """Experiment config with training outputs redirected to results/notebooks/, apart from the CLI outputs."""
    cfg = copy.deepcopy(load(config.path(relative)))
    cfg["train"]["output_dir"] = f"{NOTEBOOK_RESULTS}/train"
    cfg["train"].update(train_overrides)
    return cfg


def switch(name: str) -> bool:
    """Boolean notebook option read from an environment variable, so a cell never needs editing to change it."""
    on = os.environ.get(name, "").strip().lower() in {"1", "true", "yes"}
    print(f"{name}={int(on)}")
    return on


def ensure_reference(cfg: dict, indices: list[int] | None = None, workers: int | None = None,
                     generate: bool = False) -> dict:
    indices = list(range(cfg["reference"]["n_trajectories"])) if indices is None else list(indices)
    todo = reference.missing(cfg, indices)
    started = time.time()
    if todo and not generate:
        raise FileNotFoundError(
            f"reference trajectories {todo} are missing from {cfg['reference']['output_dir']}. Either unpack the cached "
            "artifact bundle (README, section Artifacts), or set PROTEIN_MD_GENERATE_REFERENCE=1 to run the reference MD "
            "here (about 8 min per trajectory on one core), or run `python -m protein_md bg reference` in parallel.")
    if todo:
        print(f"generating {len(todo)} reference trajectories {todo} "
              f"({cfg['reference']['production_ps']:.0f} ps each; about 8 min per trajectory on one x86 core)")
        reference.run_many(cfg, indices, workers)
    return {"reused": [i for i in indices if i not in todo], "generated": todo,
            "generation_wall_s": round(time.time() - started, 1) if todo else 0.0}


def environment_report() -> dict:
    return {"executed_utc": utc_now(), "versions": package_versions(), "hardware": hardware(),
            "git": git_state(config.ROOT)}


def setup() -> dict:
    config.require_checkout()
    plt.rcParams.update(RC_PARAMS)
    env = environment_report()
    git = env["git"]
    print("executed", env["executed_utc"], "|", env["hardware"]["platform"], "| git", (git["head"] or "n/a")[:10],
          "(dirty)" if git["dirty"] else "")
    print({k: v for k, v in env["versions"].items() if v})
    return env


def energy_hist(ax, series: dict, window: tuple[float, float] = (-120.0, 100.0), nbins: int = 44):
    """Step histograms of potential energy on a fixed window, so that the high-energy tail of flow samples does not set the scale."""
    bins = np.linspace(*window, nbins)
    for name, (values, weights) in series.items():
        ax.hist(values, bins=bins, weights=weights, density=True, histtype="step", label=name)
    ax.set(xlabel="potential energy (kJ/mol)", ylabel="density", xlim=window)
    ax.legend(fontsize=7)


def describe_artifact(path: Path) -> dict:
    p = Path(path)
    shown = p.relative_to(config.ROOT) if p.is_absolute() and p.is_relative_to(config.ROOT) else p
    return {"path": str(shown), "bytes": p.stat().st_size, "sha256": sha256(p)[:16]}


def load_precomputed(relative: str) -> dict:
    """Load a JSON result stored by the command-line pipeline; notebooks never recompute it."""
    p = config.path(relative)
    if not p.is_file():
        raise FileNotFoundError(f"{relative} not found; it is committed under experiments/*/baselines/ or produced by "
                                "`python -m protein_md bg ... evaluate`")
    print("PRECOMPUTED", json.dumps(describe_artifact(p)))
    return json.loads(p.read_text())
