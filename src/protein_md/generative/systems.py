import openmm as mm
import openmm.app as app
import openmm.unit as unit

from .. import config

KB = 0.0083144626  # kJ / (mol K)


def build(cfg: dict) -> tuple[mm.System, app.Topology, unit.Quantity]:
    pdb = app.PDBFile(str(config.path(cfg["system"]["pdb"])))
    ff = app.ForceField(*cfg["system"]["forcefield"])
    # Unconstrained, uncut, no COM remover: the energy evaluator and the reference MD share exactly this
    # Hamiltonian, and all 3N-6 internal coordinates (including X-H bonds) are physical degrees of freedom.
    system = ff.createSystem(pdb.topology, nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False,
                             removeCMMotion=False)
    return system, pdb.topology, pdb.positions


def kt(cfg: dict) -> float:
    return KB * cfg["system"]["temperature_k"]


def backbone_torsions(topology: app.Topology) -> dict[str, tuple[int, int, int, int]]:
    idx = {(a.residue.index, a.name): a.index for a in topology.atoms()}
    return {
        "phi": (idx[0, "C"], idx[1, "N"], idx[1, "CA"], idx[1, "C"]),
        "psi": (idx[1, "N"], idx[1, "CA"], idx[1, "C"], idx[2, "N"]),
    }
