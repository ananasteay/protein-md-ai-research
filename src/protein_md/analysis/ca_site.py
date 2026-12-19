import mdtraj as md
import numpy as np


def parse_ligand(spec: str) -> tuple[str, int, str]:
    resname, resseq, atom = spec.split(":")
    return resname, int(resseq), atom


def resolve_ligands(traj: md.Trajectory, ion: int, specs: list[str], cutoff_nm: float) -> np.ndarray:
    """Atom index per ligand spec: among atoms matching residue name, number and atom name, the one nearest the ion.

    Chain A and chain L both number residues from the PDB, so a number alone can match twice. Distances use the minimum
    image of frame 0: the ion is its own molecule and need not sit in the same periodic image as its ligands."""
    top, out = traj.topology, []
    for spec in specs:
        resname, resseq, atom = parse_ligand(spec)
        cand = [a.index for a in top.atoms if a.name == atom and a.residue.name == resname and a.residue.resSeq == resseq]
        if not cand:
            raise ValueError(f"ligand {spec} not found in topology")
        d = md.compute_distances(traj[0], [[ion, a] for a in cand])[0]
        if d.min() > cutoff_nm:
            raise ValueError(f"ligand {spec} is {d.min():.3f} nm from the ion in the reference frame (limit {cutoff_nm})")
        out.append(cand[int(d.argmin())])
    return np.array(out)


def trace(traj: md.Trajectory, ion: int, ligands: np.ndarray, waters: np.ndarray, shell_nm: float, chunk: int = 200):
    """Per-frame ion-ligand distances (nm, minimum image) and the water oxygens inside the shell cutoff."""
    lig, members, nearest = [], [], []
    pairs_l = np.array([[ion, a] for a in ligands])
    pairs_w = np.array([[ion, w] for w in waters])
    for start in range(0, traj.n_frames, chunk):
        part = traj[start : start + chunk]
        lig.append(md.compute_distances(part, pairs_l))
        dw = md.compute_distances(part, pairs_w)
        members += [waters[row <= shell_nm] for row in dw]
        nearest.append(dw.min(axis=1))
    return np.concatenate(lig), members, np.concatenate(nearest)


def summarize(lig_d: np.ndarray, members: list[np.ndarray], nearest: np.ndarray, names: list[str],
              shell_nm: float, lost_nm: float, time_ps: np.ndarray) -> dict:
    n_frames = len(members)
    n_water = np.array([len(m) for m in members])
    in_shell = lig_d <= shell_nm
    cn = in_shell.sum(axis=1) + n_water

    joined = left = 0
    for prev, cur in zip(members[:-1], members[1:]):
        joined += len(np.setdiff1d(cur, prev))
        left += len(np.setdiff1d(prev, cur))
    distinct = np.unique(np.concatenate(members)) if n_water.any() else np.array([], dtype=int)

    counts = {int(k): float(np.mean(cn == k)) for k in np.unique(cn)}
    return {
        "frames": n_frames,
        "time_ps": [float(time_ps[0]), float(time_ps[-1])],
        "ligands": {name: {"mean_nm": float(lig_d[:, i].mean()), "std_nm": float(lig_d[:, i].std()),
                           "max_nm": float(lig_d[:, i].max()),
                           "frames_beyond_lost_cutoff": int((lig_d[:, i] > lost_nm).sum()),
                           "first_frame_nm": float(lig_d[0, i])} for i, name in enumerate(names)},
        "protein_ligands_in_shell_fraction": float(in_shell.all(axis=1).mean()),
        "waters_in_shell": {"mean": float(n_water.mean()), "min": int(n_water.min()), "max": int(n_water.max()),
                            "at_first_frame": int(n_water[0]), "frames_with_none": int((n_water == 0).sum())},
        "coordination_number_fraction": counts,
        "water_exchange": {"joined": joined, "left": left, "distinct_waters": int(len(distinct))},
        "nearest_water_nm": {"mean": float(nearest.mean()), "max": float(nearest.max())},
        "any_ligand_lost": bool((lig_d > lost_nm).any()),
    }


def analyze(traj: md.Trajectory, cfg: dict) -> dict:
    """Ca2+ site diagnostics for `traj` (whole molecules not required: distances use the minimum image)."""
    c = cfg["ca_site"]
    ions = traj.topology.select(f"resname {c['ion_resname']} and name {c['ion_resname']}")
    if len(ions) != 1:
        raise ValueError(f"expected one {c['ion_resname']} ion, found {len(ions)}")
    ion = int(ions[0])
    ligands = resolve_ligands(traj, ion, c["ligands"], c["resolve_cutoff_nm"])
    waters = traj.topology.select("water and element O")  # mdtraj standardizes SOL/OW to HOH/O on load
    if len(waters) == 0:
        raise ValueError("no water oxygens found")
    lig_d, members, nearest = trace(traj, ion, ligands, waters, c["shell_cutoff_nm"])
    time_ps = traj.time if traj.time is not None and traj.n_frames > 1 and traj.time.any() else np.arange(traj.n_frames, dtype=float)
    return summarize(lig_d, members, nearest, c["ligands"], c["shell_cutoff_nm"], c["lost_ligand_nm"], time_ps)
