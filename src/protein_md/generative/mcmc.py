import math

import numpy as np
import torch

from .energy import OpenMMEnergy, reduced_energy
from .model import InternalFlow


def log_target(model: InternalFlow, energy: OpenMMEnergy, z: torch.Tensor):
    """log pi(z) = -u(T(z)) + log N(z) - log q(T(z)): the Boltzmann density pulled back to latent space."""
    x, log_q, valid = model.transform(z)
    u = reduced_energy(x, energy).detach()
    log_base = -0.5 * (z**2).sum(-1) - 0.5 * z.shape[-1] * math.log(2 * math.pi)
    lp = -u + log_base - log_q
    ok = valid & torch.isfinite(lp)
    return torch.where(ok, lp, torch.full_like(lp, -math.inf)), x, u


@torch.no_grad()
def latent_metropolis(model: InternalFlow, energy: OpenMMEnergy, n_chains: int, n_steps: int, step_size: float,
                      burn_in: int, generator: torch.Generator, target_acceptance: float = 0.3) -> dict:
    """Random-walk Metropolis in latent space. The step size is adapted by Robbins-Monro during burn-in only,
    then frozen, so the post-burn-in kernel is a fixed, valid MH kernel."""
    z = model.base_noise(n_chains, generator)
    lp, x, u = log_target(model, energy, z)
    bad = ~torch.isfinite(lp)
    while bad.any():  # restart chains from invalid prior draws
        z[bad] = model.base_noise(int(bad.sum()), generator)
        lp, x, u = log_target(model, energy, z)
        bad = ~torch.isfinite(lp)
    log_step = math.log(step_size)
    xs, us, acc = [], [], []
    for step in range(n_steps):
        prop = z + math.exp(log_step) * torch.randn(z.shape, generator=generator, dtype=z.dtype)
        lp_new, x_new, u_new = log_target(model, energy, prop)
        accept = torch.log(torch.rand(n_chains, generator=generator, dtype=z.dtype)) < (lp_new - lp)
        z = torch.where(accept[:, None], prop, z)
        lp = torch.where(accept, lp_new, lp)
        x = torch.where(accept[:, None, None], x_new, x)
        u = torch.where(accept, u_new, u)
        rate = accept.double().mean().item()
        if step < burn_in:
            log_step += (rate - target_acceptance) / math.sqrt(step + 1)
        else:
            xs.append(x.clone())
            us.append(u.clone())
            acc.append(rate)
    return {"x": torch.stack(xs).numpy(), "u": torch.stack(us).numpy(), "acceptance": float(np.mean(acc)),
            "step_size": math.exp(log_step)}
