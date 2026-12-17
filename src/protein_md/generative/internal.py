import math
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class ZMatrix:
    """Placement order with, for atom k >= 1, bond / angle / torsion reference atoms (indices into `order`)."""

    order: tuple[int, ...]
    bond: tuple[int, ...]
    angle: tuple[int, ...]
    torsion: tuple[int, ...]

    @property
    def n_atoms(self) -> int:
        return len(self.order)

    @property
    def dim(self) -> int:
        return 3 * self.n_atoms - 6


def build_zmatrix(bonds: list[tuple[int, int]], n_atoms: int, root: int = 0) -> ZMatrix:
    adj: dict[int, list[int]] = {i: [] for i in range(n_atoms)}
    for a, b in bonds:
        adj[a].append(b)
        adj[b].append(a)
    order, parent = [root], {}
    seen = {root}
    for atom in order:  # BFS: every atom is placed after its bonded parent
        for nb in sorted(adj[atom]):
            if nb not in seen:
                seen.add(nb)
                parent[nb] = atom
                order.append(nb)
    if len(order) != n_atoms:
        raise ValueError("molecule is not a single connected component")
    pos = {a: k for k, a in enumerate(order)}
    bond, angle, torsion = [0], [0], [0]
    for k in range(1, n_atoms):
        atom, p = order[k], parent[order[k]]
        earlier = lambda cands, *excl: sorted((c for c in cands if pos[c] < k and c not in excl), key=pos.get)
        a_cands = earlier(adj[p], atom)
        a = a_cands[0] if a_cands else None
        c = None
        if k >= 3:
            c_cands = earlier(adj[a], p, atom) or earlier(adj[p], a, atom) or earlier(order, a, p, atom)
            c = c_cands[0]
        bond.append(pos[p])
        angle.append(pos[a] if a is not None else 0)
        torsion.append(pos[c] if c is not None else 0)
    return ZMatrix(tuple(order), tuple(bond), tuple(angle), tuple(torsion))


def feature_layout(n_atoms: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-atom interleaving [r_k, theta_k, phi_k]: kind (0 bond, 1 angle, 2 torsion) and owning placement index."""
    kind, owner = [], []
    for k in range(1, n_atoms):
        for j in range(min(k, 3)):
            kind.append(j)
            owner.append(k)
    return np.array(kind), np.array(owner)


def _unit(v):
    return v / v.norm(dim=-1, keepdim=True)


def dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = _unit(b1)
    v = b0 - (b0 * b1n).sum(-1, keepdim=True) * b1n
    w = b2 - (b2 * b1n).sum(-1, keepdim=True) * b1n
    return torch.atan2((torch.cross(b1n, v, dim=-1) * w).sum(-1), (v * w).sum(-1))


def torsions(x: torch.Tensor, quads) -> torch.Tensor:
    return torch.stack([dihedral(*(x[:, i] for i in q)) for q in quads], dim=-1)


class InternalCoordinates:
    """Cartesian (B, N, 3) <-> internal vector (B, 3N-6) of bonds, angles and torsions.

    The global frame is fixed by the first three placed atoms, so rotations and translations are removed.
    """

    def __init__(self, zmat: ZMatrix):
        self.zmat = zmat
        self.kind, self.owner = feature_layout(zmat.n_atoms)
        self.kind_t = torch.as_tensor(self.kind)

    def to_internal(self, x: torch.Tensor) -> torch.Tensor:
        z = self.zmat
        xs = x[:, list(z.order)]
        feats = []
        for k in range(1, z.n_atoms):
            p = xs[:, z.bond[k]]
            d = xs[:, k] - p
            feats.append(d.norm(dim=-1))
            if k >= 2:
                a = xs[:, z.angle[k]]
                u, v = a - p, d
                cross = torch.cross(u, v, dim=-1).norm(dim=-1)
                feats.append(torch.atan2(cross, (u * v).sum(-1)))
            if k >= 3:
                feats.append(dihedral(xs[:, z.torsion[k]], xs[:, z.angle[k]], p, xs[:, k]))
        return torch.stack(feats, dim=-1)

    def to_cartesian(self, internal: torch.Tensor) -> torch.Tensor:
        z = self.zmat
        B, dtype = internal.shape[0], internal.dtype
        placed = [torch.zeros(B, 3, dtype=dtype, device=internal.device)]
        cols = {k: np.flatnonzero(self.owner == k) for k in range(1, z.n_atoms)}
        for k in range(1, z.n_atoms):
            f = internal[:, cols[k]]
            r = f[:, 0:1]
            if k == 1:
                placed.append(torch.cat([torch.zeros(B, 2, dtype=dtype, device=internal.device), r], dim=-1))
                continue
            p, a = placed[z.bond[k]], placed[z.angle[k]]
            bc = _unit(p - a)
            theta = f[:, 1:2]
            if k == 2:
                m = torch.tensor([1.0, 0.0, 0.0], dtype=dtype, device=internal.device).expand(B, 3)
                local = -torch.cos(theta) * bc + torch.sin(theta) * m
            else:
                c = placed[z.torsion[k]]
                n = _unit(torch.cross(a - c, bc, dim=-1))
                m = torch.cross(n, bc, dim=-1)
                phi = f[:, 2:3]
                local = -torch.cos(theta) * bc + torch.sin(theta) * (torch.cos(phi) * m + torch.sin(phi) * n)
            placed.append(p + r * local)
        xs = torch.stack(placed, dim=1)
        out = torch.empty_like(xs)
        out[:, list(z.order)] = xs
        return out

    def log_jacobian(self, internal: torch.Tensor) -> torch.Tensor:
        """log |d(Cartesian, global frame removed) / d(internal)| up to a constant: sum 2 log r + sum log sin(theta)."""
        r = internal[:, self.kind == 0]
        theta = internal[:, self.kind == 1]
        return 2 * torch.log(r).sum(-1) + torch.log(torch.sin(theta)).sum(-1)

    def valid(self, internal: torch.Tensor) -> torch.Tensor:
        r = internal[:, self.kind == 0]
        theta = internal[:, self.kind == 1]
        return (r > 0).all(-1) & (theta > 0).all(-1) & (theta < math.pi).all(-1)
