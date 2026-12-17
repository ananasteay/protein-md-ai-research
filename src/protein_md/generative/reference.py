import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import openmm as mm
import openmm.unit as unit

from .. import config
from ..provenance import utc_now, write_json
from . import systems


def trajectory_path(cfg: dict, index: int) -> Path:
    return config.path(cfg["reference"]["output_dir"]) / f"traj_{index:02d}.npz"


def run_trajectory(cfg: dict, index: int, threads: int = 1) -> Path:
    ref, sysc = cfg["reference"], cfg["system"]
    out = trajectory_path(cfg, index)
    if out.exists():
        return out
    system, _, positions = systems.build(cfg)
    seed = ref["seed"] + index
    temperature = sysc["temperature_k"] * unit.kelvin
    integrator = mm.LangevinMiddleIntegrator(temperature, ref["friction_per_ps"] / unit.picosecond,
                                             ref["timestep_fs"] * unit.femtosecond)
    integrator.setRandomNumberSeed(seed)
    platform = mm.Platform.getPlatformByName("CPU")
    context = mm.Context(system, integrator, platform, {"Threads": str(threads)})
    context.setPositions(positions)
    mm.LocalEnergyMinimizer.minimize(context)
    context.setVelocitiesToTemperature(temperature, seed)

    steps_per_ps = round(1.0 / (ref["timestep_fs"] * 1e-3))
    stride = round(ref["save_interval_ps"] * steps_per_ps)
    started = time.time()
    integrator.step(round(ref["equilibration_ps"] * steps_per_ps))
    n_frames = round(ref["production_ps"] * steps_per_ps / stride)
    xyz = np.empty((n_frames, system.getNumParticles(), 3), dtype=np.float32)
    energy = np.empty(n_frames)
    for i in range(n_frames):
        integrator.step(stride)
        state = context.getState(getPositions=True, getEnergy=True)
        xyz[i] = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        energy[i] = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez(tmp, xyz=xyz, potential=energy, interval_ps=ref["save_interval_ps"], seed=seed)
    tmp.replace(out)
    write_json(out.with_suffix(".json"), {"index": index, "seed": seed, "frames": n_frames, "finished": utc_now(),
                                          "wall_seconds": round(time.time() - started, 1), "openmm": mm.__version__,
                                          "threads": threads})
    return out


def missing(cfg: dict, indices: list[int] | None = None) -> list[int]:
    indices = range(cfg["reference"]["n_trajectories"]) if indices is None else indices
    return [i for i in indices if not trajectory_path(cfg, i).exists()]


def run_many(cfg: dict, indices: list[int], workers: int | None = None) -> list[Path]:
    """Generate the missing trajectories in parallel, one thread per process; finished ones are reused."""
    todo = missing(cfg, indices)
    workers = max(1, min(len(todo), workers or os.cpu_count() or 1))
    if todo:
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(run_trajectory, [cfg] * len(todo), todo))
    return [trajectory_path(cfg, i) for i in indices]


def load(cfg: dict, indices: list[int]) -> tuple[np.ndarray, np.ndarray]:
    parts = [np.load(trajectory_path(cfg, i)) for i in indices]
    return np.concatenate([p["xyz"] for p in parts]), np.concatenate([p["potential"] for p in parts])
