import itertools

import mdtraj as md
import numpy as np


CHARMM_HIS = {"HSD", "HSE", "HSP", "HISD", "HISE", "HISH", "HISP"}


def normalize_residue_names(traj: md.Trajectory) -> md.Trajectory:
    """GROMACS/CHARMM histidine names (HSD, HISE, ...) are not recognised by mdtraj's protein selection."""
    for residue in traj.topology.residues:
        if residue.name in CHARMM_HIS:
            residue.name = "HIS"
    return traj


def preprocess(traj: md.Trajectory, align_selection: str = "protein and backbone") -> md.Trajectory:
    """Make molecules whole around the protein, then superpose every frame on frame 0."""
    traj = traj[:]
    if traj.unitcell_lengths is not None:
        protein = [m for m in traj.topology.find_molecules() if any(a.residue.is_protein for a in m)]
        traj.image_molecules(inplace=True, anchor_molecules=protein or None)
    traj.superpose(traj, 0, atom_indices=traj.topology.select(align_selection))
    return traj


def rmsd(traj: md.Trajectory, reference: md.Trajectory, atom_indices: np.ndarray, frame: int = 0) -> np.ndarray:
    """RMSD in nm after optimal superposition on `atom_indices`."""
    return md.rmsd(traj, reference, frame=frame, atom_indices=atom_indices)


def rmsf(traj: md.Trajectory, atom_indices: np.ndarray, align: bool = True, n_iter: int = 5) -> np.ndarray:
    """Per-atom fluctuation about the mean structure in nm; with `align`, frames are iteratively fitted to the mean."""
    sub = traj.atom_slice(atom_indices)
    if align:
        ref = sub[0]
        for _ in range(n_iter):
            sub.superpose(ref)
            ref = md.Trajectory(sub.xyz.mean(axis=0, keepdims=True), sub.topology)
    mean = sub.xyz.mean(axis=0)
    return np.sqrt(((sub.xyz - mean) ** 2).sum(-1).mean(0))


def radius_of_gyration(traj: md.Trajectory, atom_indices: np.ndarray, masses: np.ndarray | None = None) -> np.ndarray:
    """Mass-weighted (element masses) radius of gyration in nm; pass `masses` to override."""
    return md.compute_rg(traj.atom_slice(atom_indices), masses=masses)


def backbone_dihedrals(traj: md.Trajectory) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Residue indices that have both phi and psi, and those angles in radians, shape (n_frames, n_residues)."""
    top = traj.topology
    phi_idx, phi = md.compute_phi(traj)
    psi_idx, psi = md.compute_psi(traj)
    # CA is the third atom of phi (C-N-CA-C) and the second of psi (N-CA-C-N)
    phi_res = {top.atom(int(a[2])).residue.index: k for k, a in enumerate(phi_idx)}
    psi_res = {top.atom(int(a[1])).residue.index: k for k, a in enumerate(psi_idx)}
    residues = np.array(sorted(set(phi_res) & set(psi_res)))
    return residues, phi[:, [phi_res[r] for r in residues]], psi[:, [psi_res[r] for r in residues]]


def residue_contacts(traj: md.Trajectory, cutoff: float = 0.45, min_separation: int = 3,
                     residues: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closest-heavy-atom residue distances (nm), the residue pairs, and per-pair contact frequency."""
    n = traj.n_residues
    pool = np.arange(n) if residues is None else np.asarray(residues)
    pairs = np.array([(i, j) for i, j in itertools.combinations(pool, 2) if j - i >= min_separation])
    dist, kept = md.compute_contacts(traj, contacts=pairs, scheme="closest-heavy", periodic=False)
    return dist, kept, (dist < cutoff).mean(axis=0)


def contact_map(frequency: np.ndarray, pairs: np.ndarray, n_residues: int) -> np.ndarray:
    m = np.zeros((n_residues, n_residues))
    m[pairs[:, 0], pairs[:, 1]] = frequency
    return m + m.T


def hydrogen_bonds(traj: md.Trajectory, h_acceptor_cutoff: float = 0.25, angle_cutoff_deg: float = 120.0,
                   chunk: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Baker-Hubbard-style criteria: H...A < cutoff and D-H...A > angle. Donors are N/O bearing hydrogens, acceptors
    are N/O; pairs within one residue are excluded. Returns (n_frames, n_triplets) boolean and the triplets."""
    top = traj.topology
    donors = [(b[0].index, b[1].index) if b[1].element.symbol == "H" else (b[1].index, b[0].index)
              for b in top.bonds if "H" in (b[0].element.symbol, b[1].element.symbol)
              and (b[0].element.symbol in "NO" or b[1].element.symbol in "NO")]
    donors = [(d, h) for d, h in donors if top.atom(d).element.symbol in ("N", "O") and not top.atom(d).residue.is_water]
    acceptors = [a.index for a in top.atoms if a.element.symbol in ("N", "O") and not a.residue.is_water]
    triplets = np.array([(d, h, a) for d, h in donors for a in acceptors
                         if top.atom(d).residue.index != top.atom(a).residue.index])
    if len(triplets) == 0:
        return np.zeros((traj.n_frames, 0), dtype=bool), triplets.reshape(0, 3)
    xyz = traj.xyz
    hits = []
    for start in range(0, traj.n_frames, chunk):
        sub = traj[start:start + chunk]
        d_ha = md.compute_distances(sub, triplets[:, 1:], periodic=False)
        near = d_ha < h_acceptor_cutoff
        flag = np.zeros_like(near)
        if near.any():
            frame_idx, trip_idx = np.nonzero(near)
            d, h, a = (xyz[start + frame_idx, triplets[trip_idx, k]] for k in range(3))
            v1, v2 = d - h, a - h
            cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1))
            flag[frame_idx, trip_idx] = np.degrees(np.arccos(np.clip(cos, -1, 1))) > angle_cutoff_deg
        hits.append(flag)
    hb = np.concatenate(hits)
    keep = hb.any(axis=0)
    return hb[:, keep], triplets[keep]


def pocket_residues(crystal: md.Trajectory, ligand_atoms: np.ndarray, protein_residues: list[int],
                    cutoff: float = 0.5) -> list[int]:
    """Indices (into `protein_residues`) of residues with any heavy atom within `cutoff` nm of any ligand atom."""
    top = crystal.topology
    ligand_xyz = crystal.xyz[0, ligand_atoms]
    selected = []
    for k, res_index in enumerate(protein_residues):
        atoms = [a.index for a in top.residue(res_index).atoms if a.element.symbol != "H"]
        d = np.linalg.norm(crystal.xyz[0, atoms][:, None] - ligand_xyz[None], axis=-1)
        if d.min() < cutoff:
            selected.append(k)
    return selected


def crystal_to_md(crystal: md.Trajectory, md_top: md.Topology, chains: list[str] | None = None) -> dict[int, int]:
    """Crystal protein residue index -> residue index in the simulated protein, matched by order and checked by name."""
    top = crystal.topology
    selected = [c for c in top.chains if c.chain_id in chains] if chains else list(top.chains)
    order = [r.index for c in selected for r in c.residues if r.is_protein]
    simulated = [r.index for r in md_top.residues if r.is_protein]
    if len(simulated) != len(order):
        raise ValueError(f"protein residue count differs: crystal {len(order)} vs trajectory {len(simulated)}")
    for k, (a, b) in enumerate(zip(order, simulated)):
        if top.residue(a).name != md_top.residue(b).name:
            raise ValueError(f"residue {k} mismatch: {top.residue(a).name} vs {md_top.residue(b).name}")
    return dict(zip(order, simulated))


def pocket_features(traj: md.Trajectory, residues: np.ndarray) -> np.ndarray:
    """Local features on pocket residues: C-alpha pair distances, closest-heavy-atom pair distances (nm) and the
    C-alpha radius of gyration."""
    ca = np.array([next(a.index for a in traj.topology.residue(int(r)).atoms if a.name == "CA") for r in residues])
    pairs = np.array(list(itertools.combinations(range(len(residues)), 2)))
    ca_d = md.compute_distances(traj, ca[pairs], periodic=False)
    heavy_d, _ = md.compute_contacts(traj, contacts=np.asarray(residues)[pairs], scheme="closest-heavy", periodic=False)
    rg = md.compute_rg(traj.atom_slice(ca))[:, None]
    return np.hstack([ca_d, heavy_d, rg])


def global_features(traj: md.Trajectory) -> np.ndarray:
    """Superposed C-alpha Cartesian coordinates (nm), the conventional whole-protein descriptor."""
    ca = traj.topology.select("name CA")
    aligned = traj[:]
    aligned.superpose(aligned, 0, atom_indices=ca)
    return aligned.xyz[:, ca].reshape(traj.n_frames, -1)
