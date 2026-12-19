import mdtraj as md
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components
from scipy.spatial import cKDTree

from .. import config
from ..generative import stats
from . import features as F

REPLICAS = (1, 2, 3)
RUN = "results/factor_xa_v2"
EM = f"{RUN}/em/em.gro"
CRYSTAL = "experiments/factor_xa/input/1fjs.pdb"


def replica_path(replica: int, name: str) -> str:
    return f"{RUN}/replicas/r{replica:02d}/{name}"


_SHIFTS = np.array(np.meshgrid(*[(-1, 0, 1)] * 3)).reshape(3, -1).T


def _min_image(v: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Fractional-coordinate wrap into the triclinic cell; exact for vectors much shorter than the cell (bonds)."""
    frac = np.einsum("...i,...ij->...j", v, np.linalg.inv(cell))
    return v - np.einsum("...i,...ij->...j", np.round(frac), cell)


def _nearest_image(v: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Shortest periodic image of v (frames, 3), searched over the neighbouring cells."""
    start = _min_image(v, cell)
    cand = start[:, None] + np.einsum("sk,fkj->fsj", _SHIFTS, cell)
    return cand[np.arange(len(v)), np.linalg.norm(cand, axis=2).argmin(1)]


def _bonds(xyz: np.ndarray, cell: np.ndarray, is_h: np.ndarray) -> np.ndarray:
    """Covalent pairs of one frame by distance over periodic images. Cut-offs: X-H 1.4 A (S-H is 1.34), heavy-heavy
    2.15 A (covers S-S, excludes 1-3 pairs)."""
    n = len(xyz)
    frac = np.mod(xyz @ np.linalg.inv(cell), 1.0)
    images = ((frac[None] + _SHIFTS[:, None]) @ cell).reshape(-1, 3)
    pairs = cKDTree(images).query_pairs(0.215, output_type="ndarray") % n
    pairs = np.unique(np.sort(pairs[pairs[:, 0] != pairs[:, 1]], axis=1), axis=0)
    d = np.linalg.norm(_min_image(xyz[pairs[:, 0]] - xyz[pairs[:, 1]], cell), axis=1)
    hh = is_h[pairs].all(axis=1)
    return pairs[~hh & np.where(is_h[pairs].any(axis=1), d < 0.14, True)]


def _unwrap(xyz: np.ndarray, cell: np.ndarray, top: md.Topology) -> np.ndarray:
    """Make every protein chain whole in every frame by walking its bond graph with minimum-image steps, carry the
    largest chain continuously in time, put the other chains next to it and each ion at its image nearest to the
    protein. xyz: (frames, atoms, 3) nm; cell: (frames, 3, 3) box vectors."""
    prot = top.select("protein")
    ions = top.select("resname CA NA")
    is_h = np.array([a.element.symbol == "H" for a in top.atoms])[prot]
    edges = _bonds(xyz[0, prot], cell[0], is_h)
    graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(prot),) * 2)
    n_comp, label = connected_components(graph, directed=False)
    out = xyz.copy()
    p = out[:, prot]
    for comp in range(n_comp):
        order, parent = breadth_first_order(graph, np.flatnonzero(label == comp)[0], directed=False)
        for child in order[1:]:
            p[:, child] = p[:, parent[child]] + _min_image(p[:, child] - p[:, parent[child]], cell)
    sizes = np.bincount(label)
    big = label == sizes.argmax()
    step = p[:, big].mean(1) - p[0, big].mean(0)
    p += (_min_image(step, cell) - step)[:, None]
    anchor = p[:, big].mean(1)
    for comp in np.flatnonzero((sizes > 1) & (np.arange(n_comp) != sizes.argmax())):
        m = label == comp
        gap = p[:, m].mean(1) - anchor
        p[:, m] += (_nearest_image(gap, cell) - gap)[:, None]
    out[:, prot] = p
    for i in ions:
        d = np.linalg.norm(_min_image(p - out[:, i, None], cell[:, None]), axis=2)
        near = p[np.arange(len(p)), d.argmin(1)]
        out[:, i] = near + _nearest_image(out[:, i] - near, cell)
    return out


def _whole(coords: str, gro: str, out: str) -> md.Trajectory:
    """Protein, Ca2+ and Na+ with chains whole, cached as xtc. Reading the full solvated production xtc is chunked."""
    out_path = config.path(out)
    top_full = md.load(str(config.path(gro))).topology
    top_full = F.normalize_residue_names(md.Trajectory(np.zeros((1, top_full.n_atoms, 3)), top_full)).topology
    keep = top_full.select("protein or resname CA NA")
    sub = top_full.subset(keep)
    if not out_path.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        path = str(config.path(coords))
        chunks = [md.load(path, atom_indices=keep)] if path.endswith(".gro") else \
            md.iterload(path, top=top_full, chunk=200, atom_indices=keep)
        raw = md.join(list(chunks))
        out = md.Trajectory(_unwrap(raw.xyz, raw.unitcell_vectors, sub), sub, time=raw.time)
        out.unitcell_vectors = raw.unitcell_vectors
        out.save_xtc(str(out_path))
    return md.load(str(out_path), top=sub)


def reference() -> md.Trajectory:
    """Minimised structure, the common start of all replicas."""
    return _whole(EM, EM, f"{RUN}/analysis/em_whole.xtc")


def load_protein(replica: int) -> md.Trajectory:
    """Production frames of one replica (protein, Ca2+, Na+), superposed on the minimised structure by backbone."""
    traj = _whole(replica_path(replica, "md/md.xtc"), replica_path(replica, "md/md.gro"),
                  f"{RUN}/analysis/r{replica:02d}/md_whole.xtc")
    return traj.superpose(reference(), atom_indices=traj.topology.select("protein and backbone"))


def pocket_groups(groups: dict[str, list[int]], md_top: md.Topology, chains: tuple[str, ...] = ("A", "L"),
                  chain: str = "A") -> dict[str, np.ndarray]:
    """Residue indices of each pocket group in the simulated protein; the numbers are PDB numbers of `chain`."""
    crystal = md.load(str(config.path(CRYSTAL)))
    to_md = F.crystal_to_md(crystal, md_top, list(chains))
    number = {r.resSeq: r.index for r in crystal.topology.residues if r.chain.chain_id == chain and r.is_protein}
    return {name: np.array([to_md[number[n]] for n in nums]) for name, nums in groups.items()}


def block_mean(x: np.ndarray, n_blocks: int = 5) -> tuple[float, float]:
    """Mean and standard error of the mean from contiguous blocks."""
    means = np.array([b.mean() for b in np.array_split(np.asarray(x, dtype=float), n_blocks)])
    return float(means.mean()), float(means.std(ddof=1) / np.sqrt(n_blocks))


def effective_samples(x: np.ndarray) -> float:
    return len(x) / stats.integrated_autocorrelation_time(np.asarray(x, dtype=float))


def rmsip(a: np.ndarray, b: np.ndarray) -> float:
    """Root-mean-square inner product of two sets of orthonormal vectors (columns); 1 means the same subspace."""
    return float(np.sqrt(((a.T @ b) ** 2).sum() / a.shape[1]))


def crystal_ca_pairs(md_top: md.Topology) -> tuple[md.Trajectory, np.ndarray, np.ndarray]:
    """1FJS (chains A, L), its C-alpha indices and the matching C-alpha indices of the simulated protein."""
    crystal = md.load(str(config.path(CRYSTAL)))
    to_md = F.crystal_to_md(crystal, md_top, ["A", "L"])
    ca = lambda top, i: next(a.index for a in top.residue(i).atoms if a.name == "CA")
    keys = sorted(to_md)
    return crystal, np.array([ca(crystal.topology, k) for k in keys]), np.array([ca(md_top, to_md[k]) for k in keys])


def _atom(top: md.Topology, residue: int, name: str) -> int:
    return next(a.index for a in top.residue(int(residue)).atoms if a.name == name)


def pocket_series(traj: md.Trajectory, groups: dict[str, np.ndarray], start: md.Trajectory) -> dict[str, np.ndarray]:
    """Time series of the pocket descriptors fixed in the Stage B config (nm, or nm for RMSD).

    S4 box: closest-heavy distances between the three aromatic residues; 99-loop: backbone RMSD to `start` after
    superposing on the other pocket groups; triad: His57 NE2 to Ser195 OG and His57 ND1 to Asp102 OD1/OD2 (minimum)."""
    top = traj.topology
    s4 = groups["S4"]
    pairs = [(s4[0], s4[1]), (s4[0], s4[2]), (s4[1], s4[2])]
    box, _ = md.compute_contacts(traj, contacts=pairs, scheme="closest-heavy", periodic=False)
    out = {"S4 Y99-F174": box[:, 0], "S4 Y99-W215": box[:, 1], "S4 F174-W215": box[:, 2]}
    his, asp, ser = groups["triad"]
    out["triad H57-S195"] = md.compute_distances(traj, [[_atom(top, his, "NE2"), _atom(top, ser, "OG")]], periodic=False)[:, 0]
    carboxylate = [[_atom(top, his, "ND1"), _atom(top, asp, n)] for n in ("OD1", "OD2")]
    out["triad H57-D102"] = md.compute_distances(traj, carboxylate, periodic=False).min(1)
    d189, s195 = groups["S1"][0], groups["triad"][2]
    out["S1 D189-S195"] = md.compute_distances(traj, [[_atom(top, d189, "CG"), _atom(top, s195, "OG")]], periodic=False)[:, 0]
    rest = np.concatenate([top.select(f"residue {r + 1} and backbone") for g in ("S1", "S4", "triad") for r in groups[g]])
    loop = np.concatenate([top.select(f"residue {r + 1} and backbone") for r in groups["loop99"]])
    aligned = traj.superpose(start, atom_indices=rest)
    ref = start.xyz[0, loop]
    out["99-loop RMSD"] = np.sqrt(((aligned.xyz[:, loop] - ref) ** 2).sum(-1).mean(1))
    return out


def pca(traj: md.Trajectory, atom_indices: np.ndarray, n: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Leading principal axes (columns) and explained-variance fractions of superposed coordinates."""
    x = traj.atom_slice(atom_indices)
    x.superpose(x, 0)
    flat = x.xyz.reshape(len(x), -1)
    _, s, vt = np.linalg.svd(flat - flat.mean(0), full_matrices=False)
    return vt[:n].T, (s**2 / (s**2).sum())[:n]
