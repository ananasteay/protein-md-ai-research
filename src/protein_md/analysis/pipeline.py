import time

import mdtraj as md
import numpy as np
from matplotlib.figure import Figure

from .. import config
from ..provenance import git_state, hardware, sha256, utc_now, write_json
from . import features as F
from . import selection as S


def crystal_pocket(cfg: dict, md_top: md.Topology) -> np.ndarray:
    """Pocket residues from the crystal complex, mapped to the simulated protein by residue order and name."""
    p = cfg["pocket"]
    if "residues" in p:
        return np.array(p["residues"])
    crystal = md.load(str(config.path(p["crystal_pdb"])))
    top = crystal.topology
    chains = [c for c in top.chains if c.chain_id in p["chains"]] if "chains" in p else list(top.chains)
    order = [r.index for c in chains for r in c.residues if r.is_protein]
    ligand = top.select(f"resname {p['ligand_resname']} and not element H")
    if len(ligand) == 0:
        raise ValueError(f"ligand {p['ligand_resname']} not found in {p['crystal_pdb']}")
    local = F.pocket_residues(crystal, ligand, order, p["cutoff_nm"])
    md_res = [r.index for r in md_top.residues if r.is_protein]
    if len(md_res) != len(order):
        raise ValueError(f"protein residue count differs: crystal {len(order)} vs trajectory {len(md_res)}")
    for k, (a, b) in enumerate(zip(order, md_res)):
        if top.residue(a).name != md_top.residue(b).name:
            raise ValueError(f"residue {k} mismatch: {top.residue(a).name} vs {md_top.residue(b).name}")
    return np.array([md_res[k] for k in local])


def run(cfg: dict) -> dict:
    out = config.path(cfg["output"]["dir"])
    out.mkdir(parents=True, exist_ok=True)
    inp = cfg["input"]
    top_path, traj_path = config.path(inp["topology"]), config.path(inp["trajectory"])
    t0 = time.time()
    raw = md.load(str(traj_path), top=str(top_path), stride=inp.get("stride", 1))
    traj = F.preprocess(F.normalize_residue_names(raw), cfg["align"]["selection"])
    topo = traj.topology
    ca = topo.select("protein and name CA")
    backbone = topo.select("protein and backbone")
    protein = topo.select("protein")
    time_ps = traj.time if traj.time is not None and traj.time.any() else np.arange(traj.n_frames, dtype=float)

    rmsd = F.rmsd(traj, traj, backbone, 0) * 10
    rmsf = F.rmsf(traj, ca) * 10
    rg = F.radius_of_gyration(traj, protein) * 10
    dist, pairs, freq = F.residue_contacts(traj, cfg["analysis"]["contact_cutoff_nm"])
    hb, _ = F.hydrogen_bonds(traj.atom_slice(protein), cfg["analysis"]["hbond_h_a_cutoff_nm"],
                             cfg["analysis"]["hbond_angle_deg"])
    _, phi, psi = F.backbone_dihedrals(traj)

    sel = cfg["selection"]
    n_dev = int(traj.n_frames * sel["dev_fraction"])
    dev, test = traj[:n_dev], traj[n_dev:]
    pocket = crystal_pocket(cfg, topo)
    feats = {"global_ca_coordinates": F.global_features(dev), "pocket_distances": F.pocket_features(dev, pocket)}
    comparison = S.compare_strategies(dev, test, feats, ca, sel["k"], sel["n_components"], sel["seed"], sel["n_random"])

    reps_dir = out / "representatives"
    reps_dir.mkdir(exist_ok=True)
    for name in feats:
        for rank, idx in enumerate(comparison[name]["representatives"]):
            dev[idx].atom_slice(protein).save_pdb(str(reps_dir / f"{name}_{rank}_frame{idx}.pdb"))

    _figures(out, time_ps, rmsd, rmsf, rg, topo, ca, hb, phi, psi, freq, pairs, traj.n_residues, feats, comparison,
             sel["n_components"], sel["seed"], dev)

    record = {"generated": utc_now(), "wall_s": time.time() - t0,
              "input": {"topology_sha256": sha256(top_path), "trajectory_sha256": sha256(traj_path),
                        "n_frames": traj.n_frames, "length_ps": float(time_ps[-1] - time_ps[0]),
                        "n_dev_frames": n_dev, "n_test_frames": traj.n_frames - n_dev},
              "diagnostics": {"rmsd_ca_backbone_A": {"mean": float(rmsd.mean()), "max": float(rmsd.max())},
                              "rg_A": {"mean": float(rg.mean()), "std": float(rg.std(ddof=1))},
                              "rmsf_A": {"mean": float(rmsf.mean()), "max": float(rmsf.max())},
                              "hbonds_per_frame": {"mean": float(hb.sum(1).mean()), "std": float(hb.sum(1).std(ddof=1))},
                              "persistent_contacts_fraction_gt_0.9": float((freq > 0.9).mean())},
              "pocket_residue_indices": pocket.tolist(), "selection": comparison,
              "hardware": hardware(), "git": git_state(config.ROOT)}
    write_json(out / "analysis.json", record)
    return record


def _figures(out, t, rmsd, rmsf, rg, topo, ca, hb, phi, psi, freq, pairs, n_res, feats, comparison, n_comp, seed, dev):
    fig = Figure(figsize=(12, 3.2), layout="constrained")
    ax = fig.subplots(1, 3)
    ax[0].plot(t / 1000, rmsd)
    ax[0].set(xlabel="time (ns)", ylabel="backbone RMSD (Å)", title="RMSD to first frame")
    ax[1].plot([topo.atom(i).residue.resSeq for i in ca], rmsf)
    ax[1].set(xlabel="residue", ylabel="C-alpha RMSF (Å)", title="RMSF")
    ax[2].plot(t / 1000, rg)
    ax[2].set(xlabel="time (ns)", ylabel="Rg (Å)", title="radius of gyration")
    fig.savefig(out / "structural_diagnostics.png", dpi=150)

    fig = Figure(figsize=(12, 3.4), layout="constrained")
    ax = fig.subplots(1, 3)
    ax[0].plot(t / 1000, hb.sum(1))
    ax[0].set(xlabel="time (ns)", ylabel="hydrogen bonds", title="H-bonds (H···A < 2.5 Å, angle > 120°)")
    ax[1].imshow(F.contact_map(freq, pairs, n_res), origin="lower", cmap="magma", vmin=0, vmax=1)
    ax[1].set(xlabel="residue index", ylabel="residue index", title="contact frequency")
    ax[2].scatter(np.degrees(phi).ravel(), np.degrees(psi).ravel(), s=1, alpha=0.2)
    ax[2].set(xlabel=r"$\phi$ (deg)", ylabel=r"$\psi$ (deg)", title="Ramachandran", xlim=(-180, 180), ylim=(-180, 180))
    fig.savefig(out / "hbonds_contacts_dihedrals.png", dpi=150)

    fig = Figure(figsize=(4.2 * (len(feats) + 1), 3.6), layout="constrained")
    axes = fig.subplots(1, len(feats) + 1)
    for ax, (name, f) in zip(axes, feats.items()):
        emb = S.fit_embedding(f, n_comp, seed)
        z = emb.transform(f)
        reps = comparison[name]["representatives"]
        ax.scatter(z[:, 0], z[:, 1], c=np.arange(len(z)), s=6, cmap="viridis")
        ax.scatter(z[reps, 0], z[reps, 1], c="red", marker="x", s=60, label="representatives")
        ax.set(title=f"{name}\nPCA of development frames", xlabel="PC1", ylabel="PC2")
        ax.legend(fontsize=7)
    names = list(feats)
    vals = [comparison[n]["coverage_rmsd_nm"] * 10 for n in names]
    r = comparison["random"]
    axes[-1].bar(names + ["random (mean ± sd)"], vals + [r["coverage_rmsd_nm_mean"] * 10],
                 yerr=[0] * len(vals) + [r["coverage_rmsd_nm_std"] * 10])
    axes[-1].set(ylabel="held-out coverage RMSD (Å)", title="lower is better")
    axes[-1].tick_params(axis="x", labelrotation=20)
    fig.savefig(out / "selection.png", dpi=150)
