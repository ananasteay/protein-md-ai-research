import numpy as np
import openmm as mm
import openmm.unit as unit
import torch

from . import systems


class OpenMMEnergy:
    """Reduced potential u = U / kT and its Cartesian gradient from one OpenMM context (positions in nm)."""

    def __init__(self, cfg: dict, platform: str = "CPU", threads: int = 1):
        system, self.topology, _ = systems.build(cfg)
        self.kt = systems.kt(cfg)
        self.n_atoms = system.getNumParticles()
        integrator = mm.VerletIntegrator(1e-3)
        self.context = mm.Context(system, integrator, mm.Platform.getPlatformByName(platform),
                                  {"Threads": str(threads)} if platform == "CPU" else {})

    def evaluate(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(x)
        u, grad = np.empty(n), np.empty((n, self.n_atoms, 3))
        for i in range(n):
            self.context.setPositions(x[i])
            st = self.context.getState(getEnergy=True, getForces=True)
            u[i] = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) / self.kt
            grad[i] = -st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer) / self.kt
        return u, grad

    def potential(self, x: np.ndarray) -> np.ndarray:
        return self.evaluate(x)[0] * self.kt


class _Reduced(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, energy):
        u, grad = energy.evaluate(x.detach().cpu().numpy().astype(np.float64))
        grad = np.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
        ctx.save_for_backward(torch.as_tensor(grad, dtype=x.dtype, device=x.device))
        return torch.as_tensor(u, dtype=x.dtype, device=x.device)

    @staticmethod
    def backward(ctx, grad_out):
        (grad,) = ctx.saved_tensors
        return grad * grad_out[:, None, None], None


def reduced_energy(x: torch.Tensor, energy: OpenMMEnergy) -> torch.Tensor:
    return _Reduced.apply(x, energy)


def soft_cap(u: torch.Tensor, cap: float) -> torch.Tensor:
    # Training-time only: linear-then-logarithmic growth tames the repulsive wall for untrained samples.
    # Evaluation and reweighting always use the uncapped energy.
    return torch.where(u < cap, u, cap + torch.log1p(torch.clamp(u - cap, min=0.0)))
