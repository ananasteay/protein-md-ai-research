import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .flows import GaussianFlow, RealNVP
from .internal import InternalCoordinates, ZMatrix

TWO_PI = 2 * math.pi
EPS = 1e-6


def torsion_cuts(torsion_values: np.ndarray, bins: int = 72) -> np.ndarray:
    """Place the periodic cut of each torsion in its lowest-density bin so the density is not split."""
    edges = np.linspace(-math.pi, math.pi, bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    cuts = []
    for col in torsion_values.T:
        hist, _ = np.histogram(col, bins=edges)
        hist = np.convolve(np.r_[hist[-1], hist, hist[0]], np.ones(3) / 3, mode="valid")
        cuts.append(centers[int(np.argmin(hist))])
    return np.array(cuts)


class Standardizer(nn.Module):
    """Internal coordinates -> unconstrained variables with exact log-Jacobian: z-scored bonds and angles; torsions cut at a low-density angle, mapped to (0, 1), logit-transformed and z-scored."""

    def __init__(self, kind: np.ndarray, internal_train: torch.Tensor):
        super().__init__()
        self.register_buffer("kind", torch.as_tensor(kind))
        tor = self.kind == 2
        cut = torch.as_tensor(torsion_cuts(internal_train[:, tor].cpu().numpy()), dtype=internal_train.dtype)
        self.register_buffer("cut", cut)
        mean = torch.zeros(internal_train.shape[1], dtype=internal_train.dtype)
        std = torch.ones_like(mean)
        t = self._pre(internal_train, cut)
        mean[:] = t.mean(0)
        std[:] = t.std(0)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def _pre(self, internal, cut):
        out = internal.clone()
        tor = self.kind == 2
        s = torch.remainder(internal[:, tor] - cut, TWO_PI) / TWO_PI
        s = s.clamp(EPS, 1 - EPS)
        out[:, tor] = torch.log(s) - torch.log1p(-s)
        return out

    def encode(self, internal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tor = self.kind == 2
        s = (torch.remainder(internal[:, tor] - self.cut, TWO_PI) / TWO_PI).clamp(EPS, 1 - EPS)
        y = (self._pre(internal, self.cut) - self.mean) / self.std
        log_det = -torch.log(self.std).sum() - tor.sum() * math.log(TWO_PI) - (torch.log(s) + torch.log1p(-s)).sum(-1)
        return y, log_det

    def decode(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns internal coordinates and log|dinternal/dy|."""
        tor = self.kind == 2
        t = y * self.std + self.mean
        out = t.clone()
        out[:, tor] = self._wrap(self.cut + TWO_PI * torch.sigmoid(t[:, tor]))
        # log s + log(1 - s) via log-sigmoid: finite and differentiable even when sigmoid saturates
        log_det = (torch.log(self.std).sum() + tor.sum() * math.log(TWO_PI)
                   + (F.logsigmoid(t[:, tor]) + F.logsigmoid(-t[:, tor])).sum(-1))
        return out, log_det

    @staticmethod
    def _wrap(angle):
        return torch.remainder(angle + math.pi, TWO_PI) - math.pi


class InternalFlow(nn.Module):
    """RealNVP on standardised internal coordinates. Densities are reported in the Cartesian measure
    (global translations and rotations integrated out), so exp(-u(x)) / q(x) is a valid importance weight."""

    def __init__(self, zmat: ZMatrix, internal_train: torch.Tensor, n_layers: int, hidden: int,
                 gaussian_baseline: bool = False):
        super().__init__()
        self.coords = InternalCoordinates(zmat)
        self.standardizer = Standardizer(self.coords.kind, internal_train)
        if gaussian_baseline:
            y, _ = self.standardizer.encode(internal_train)
            self.flow = GaussianFlow(zmat.dim).to(internal_train.dtype).fit(y)
        else:
            self.flow = RealNVP(zmat.dim, n_layers, hidden).to(internal_train.dtype)
        self.register_buffer("fallback", internal_train.median(0).values)

    def log_prob_internal(self, internal: torch.Tensor) -> torch.Tensor:
        y, ld_enc = self.standardizer.encode(internal)
        return self.flow.log_prob(y) + ld_enc

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        internal = self.coords.to_internal(x)
        return self.log_prob_internal(internal) - self.coords.log_jacobian(internal)

    def transform(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """z -> (x, log q(x), valid) without re-encoding x."""
        y, ld_flow = self.flow.inverse(z)
        internal, ld_dec = self.standardizer.decode(y)
        valid = self.coords.valid(internal)
        safe = torch.where(valid[:, None], internal, self.fallback)
        x = self.coords.to_cartesian(safe)
        log_base = -0.5 * (z**2).sum(-1) - 0.5 * z.shape[-1] * math.log(TWO_PI)
        log_q = log_base - ld_flow - ld_dec - self.coords.log_jacobian(safe)
        return x, log_q, valid

    def base_noise(self, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
        return torch.randn(n, self.flow.dim, dtype=self.fallback.dtype, generator=generator)

    @torch.no_grad()
    def sample(self, n: int, generator: torch.Generator | None = None):
        return self.transform(self.base_noise(n, generator))
