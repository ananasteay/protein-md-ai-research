import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from .. import config
from ..provenance import git_state, hardware, utc_now, write_json
from . import data, evaluate, plots, stats, systems, train
from .energy import OpenMMEnergy


def eval_dir(cfg: dict) -> Path:
    return config.path(cfg["evaluate"]["output_dir"])


def model_checkpoints(cfg: dict) -> dict[str, Path]:
    found = {"realnvp_nll": train.output_dir(cfg, "nll") / "best.pt"}
    root = config.path(cfg["train"]["output_dir"])
    found.update({f"realnvp_{d.name}": d / "final.pt" for d in sorted(root.glob("mixed*"))})
    return {name: p for name, p in found.items() if p.exists()}


def mcmc_path(cfg: dict, name: str) -> Path:
    return eval_dir(cfg) / f"mcmc_{name}.npz"


def run(cfg: dict) -> dict:
    ev, out = cfg["evaluate"], eval_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    datasets = {k: data.load_split(cfg, k) for k in ("train", "dev", "test")}
    zmat, topology = data.zmatrix_for(cfg)
    kt = systems.kt(cfg)
    energy = OpenMMEnergy(cfg, platform=ev.get("platform", "CPU"))
    internal = {k: data.internal_of(d.xyz, zmat) for k, d in datasets.items()}
    bins = ev["rama_bins"]

    check = datasets["test"]
    recomputed = energy.potential(check.xyz[:500].numpy())
    ref = evaluate.reference_summary(cfg, topology, datasets, bins, kt)
    ref["evaluator_vs_md_potential_kj_mol"] = {
        "n_frames": 500, "max_abs_difference": float(np.abs(recomputed - check.potential[:500].numpy()).max())}
    angles = ref.pop("angles")
    ref_p = {"test": stats.circular_free_energy(angles["test"], None, bins)[1],
             "pooled": stats.circular_free_energy(angles["pooled"], None, bins)[1]}
    models = {"gaussian_baseline": train.build_model(cfg, zmat, internal["train"], gaussian=True)}
    models.update({n: train.load_model(cfg, p) for n, p in model_checkpoints(cfg).items()})

    rng = np.random.default_rng(ev["seed"])
    results, panels, energies, log_ws = {}, [("reference: held-out\ntrajectory", angles["test"], None),
                                                     (f"reference: pooled\n{cfg['reference']['n_trajectories']} trajectories", angles["pooled"], None)], {}, {}
    energies["reference (held-out trajectory)"] = (datasets["test"].potential.numpy(), None)
    for name, model in models.items():
        s, full, entry = evaluate.sample_and_summarize(model, energy, topology, ev["n_samples"], ev["batch_size"],
                                                       ev["seed"], bins, kt, ref_p, rng)
        ok = s.valid & np.isfinite(s.log_w)
        a = full[ok]
        entry["test_nll_internal_measure"] = train.nll(model, internal["test"])
        entry["dev_nll_internal_measure"] = train.nll(model, internal["dev"])
        results[name] = entry
        if ok.any():
            w = np.exp(s.log_w[ok] - s.log_w[ok].max())
            panels += [(f"{name}\nunweighted", a, None), (f"{name}\nreweighted", a, w)]
            energies[f"{name} unweighted"] = (s.u[ok] * kt, None)
            energies[f"{name} reweighted"] = (s.u[ok] * kt, w)
            log_ws[name] = s.log_w
        np.savez_compressed(out / f"samples_{name}.npz", x=s.x.astype(np.float32), log_q=s.log_q, u=s.u, valid=s.valid)

    mcmc = {}
    for name in models:
        if mcmc_path(cfg, name).exists():
            m = np.load(mcmc_path(cfg, name))
            mcmc[name] = json.loads(str(m["summary"]))
            flat = m["angles"].reshape(-1, 2)
            panels.append((f"{name}\nlatent MCMC", flat, None))
            energies[f"{name} latent MCMC"] = (m["u"].reshape(-1) * kt, None)

    meta = (f"{ev['n_samples']} flow samples/model; OpenMM {cfg['system']['forcefield']} {cfg['system']['temperature_k']:.0f} K; "
            f"{platform.system()} {platform.machine()} CPU run")
    plots.ramachandran(out / "ramachandran.png", panels, bins, meta)
    plots.energy_histograms(out / "energy_histograms.png", energies, meta)
    plots.weight_diagnostics(out / "weights.png", log_ws, meta)
    nll_log = train.output_dir(cfg, "nll") / "log.jsonl"
    if nll_log.exists():
        plots.training_curves(out / "training_curves.png", nll_log, next(iter(sorted(config.path(cfg["train"]["output_dir"]).glob("mixed*/log.jsonl"))), None))

    record = {"generated": utc_now(), "reference": ref, "models": results, "latent_mcmc": mcmc,
              "training_wall_s": {n: json.loads(p.read_text()).get("wall_s") for n, p in
                                  ((n, train.output_dir(cfg, d) / "complete.json") for n, d in
                                   (("realnvp_nll", "nll"), *((f"realnvp_{d.name}", d.name) for d in sorted(config.path(cfg["train"]["output_dir"]).glob("mixed*"))))) if p.exists()},
              "hardware": hardware(), "python": platform.python_version(), "git": git_state(config.ROOT),
              "seed": ev["seed"], "provenance": f"{platform.system()} {platform.machine()} CPU run of the pipeline; sandbox runs are validation runs, not production results"}
    write_json(out / "evaluation.json", record)
    return record


def run_mcmc(cfg: dict, name: str) -> dict:
    from . import mcmc

    m, out = cfg["mcmc"], eval_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    ckpts = model_checkpoints(cfg)
    model = train.load_model(cfg, ckpts[name])
    _, topology = data.zmatrix_for(cfg)
    energy = OpenMMEnergy(cfg)
    gen = torch.Generator().manual_seed(cfg["evaluate"]["seed"] + 7)
    t0 = time.time()
    res = mcmc.latent_metropolis(model, energy, m["n_chains"], m["n_steps"], m["step_size"], m["burn_in"], gen)
    wall = time.time() - t0
    steps, chains = res["u"].shape
    angles = data.backbone_angles(torch.as_tensor(res["x"].reshape(-1, *res["x"].shape[2:])), topology).reshape(steps, chains, 2)
    tau = stats.integrated_autocorrelation_time(np.cos(angles[:, :, 0]))
    summary = {"model": name, "n_chains": m["n_chains"], "n_steps_after_burn_in": steps, "burn_in": m["burn_in"],
               "acceptance": res["acceptance"], "adapted_step_size": res["step_size"], "tau_cos_phi_steps": tau,
               "ess_cos_phi": steps * chains / tau, "energy_calls": (steps + m["burn_in"] + 1) * chains, "wall_s": wall,
               "tau_estimate_reliable": bool(steps >= 50 * tau),
               "note": "chains start from the flow prior, so burn-in is not a convergence guarantee"}
    np.savez_compressed(mcmc_path(cfg, name), angles=angles, u=res["u"], summary=json.dumps(summary))
    plots.mcmc_traces(out / f"mcmc_trace_{name}.png", angles[:, :, 0], res["acceptance"], "sandbox validation run")
    write_json(out / f"mcmc_{name}.json", summary)
    return summary
