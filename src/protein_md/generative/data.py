from dataclasses import dataclass

import numpy as np
import openmm.app as app
import torch

from . import reference, systems
from .internal import InternalCoordinates, build_zmatrix, torsions


@dataclass
class Dataset:
    xyz: torch.Tensor
    potential: torch.Tensor  # kJ/mol from the reference MD


def zmatrix_for(cfg: dict):
    _, topology, _ = systems.build(cfg)
    bonds = [(b.atom1.index, b.atom2.index) for b in topology.bonds()]
    return build_zmatrix(bonds, topology.getNumAtoms()), topology


def load_split(cfg: dict, split: str, dtype=torch.float64) -> Dataset:
    xyz, pot = reference.load(cfg, cfg["reference"][split])
    return Dataset(torch.as_tensor(xyz, dtype=dtype), torch.as_tensor(pot, dtype=dtype))


def backbone_angles(x: torch.Tensor, topology: app.Topology) -> np.ndarray:
    quads = list(systems.backbone_torsions(topology).values())
    return torsions(x, quads).numpy()


def internal_of(x: torch.Tensor, zmat) -> torch.Tensor:
    return InternalCoordinates(zmat).to_internal(x)
