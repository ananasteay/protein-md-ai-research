import math

import torch
from torch import nn


class AffineCoupling(nn.Module):
    """Conditions on the masked dimensions and applies z = x * exp(s) + t to the rest."""

    def __init__(self, dim: int, mask: torch.Tensor, hidden: int = 128):
        super().__init__()
        self.register_buffer("mask", mask.float())
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 2 * dim))
        nn.init.zeros_(self.net[-1].weight)  # identity map at initialisation
        nn.init.zeros_(self.net[-1].bias)

    def _st(self, conditioning: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s, t = self.net(conditioning * self.mask).chunk(2, dim=-1)
        free = 1.0 - self.mask
        return torch.tanh(s) * free, t * free  # bounded scale keeps exp(s) finite

    def forward(self, x):
        s, t = self._st(x)
        return x * torch.exp(s) + t, s.sum(-1)  # log|det dz/dx|

    def inverse(self, z):
        s, t = self._st(z)  # conditioning dims are unchanged, so s, t are identical to the forward pass
        return (z - t) * torch.exp(-s), -s.sum(-1)  # log|det dx/dz|


class RealNVP(nn.Module):
    """x -> z with standard normal base: log q(x) = log N(z) + log|det dz/dx|."""

    def __init__(self, dim: int, n_layers: int = 6, hidden: int = 128):
        super().__init__()
        base = (torch.arange(dim) % 2).float()
        masks = [base if i % 2 == 0 else 1.0 - base for i in range(n_layers)]
        self.dim = dim
        self.layers = nn.ModuleList(AffineCoupling(dim, m, hidden) for m in masks)

    def forward(self, x):
        log_det = torch.zeros(x.shape[:-1], dtype=x.dtype, device=x.device)
        for layer in self.layers:
            x, ld = layer(x)
            log_det = log_det + ld
        return x, log_det

    def inverse(self, z):
        log_det = torch.zeros(z.shape[:-1], dtype=z.dtype, device=z.device)
        for layer in reversed(self.layers):
            z, ld = layer.inverse(z)
            log_det = log_det + ld
        return z, log_det

    def log_prob(self, x):
        z, log_det = self(x)
        log_base = -0.5 * (z**2).sum(-1) - 0.5 * self.dim * math.log(2 * math.pi)
        return log_base + log_det

    @torch.no_grad()
    def sample(self, n: int, generator: torch.Generator | None = None):
        ref = next(self.parameters())
        z = torch.randn(n, self.dim, dtype=ref.dtype, device=ref.device, generator=generator)
        x, _ = self.inverse(z)
        return x, self.log_prob(x)


class GaussianFlow(nn.Module):
    """Full-covariance Gaussian as an affine flow z = L^-1 (x - mu); the non-neural baseline for RealNVP."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("chol", torch.eye(dim))

    def fit(self, x: torch.Tensor) -> "GaussianFlow":
        self.mu = x.mean(0)
        self.chol = torch.linalg.cholesky(torch.cov(x.T) + 1e-9 * torch.eye(self.dim, dtype=x.dtype))
        return self

    def forward(self, x):
        z = torch.linalg.solve_triangular(self.chol, (x - self.mu).T, upper=False).T
        return z, (-torch.log(torch.diagonal(self.chol).abs()).sum()).expand(x.shape[:-1])

    def inverse(self, z):
        return z @ self.chol.T + self.mu, torch.log(torch.diagonal(self.chol).abs()).sum().expand(z.shape[:-1])

    def log_prob(self, x):
        z, log_det = self(x)
        return -0.5 * (z**2).sum(-1) - 0.5 * self.dim * math.log(2 * math.pi) + log_det
