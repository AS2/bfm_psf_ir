"""Probabilistic PSF parameter model: known metadata -> distribution over unknowns."""
from __future__ import annotations

import torch
import torch.nn as nn

from .psf_vae import CNNEncoder
from .psf_forward import PhysicalPSFRenderer

__all__ = ["ProbPSFModel"]


class ProbPSFModel(nn.Module):
    def __init__(self, known_dim: int, coeff_dim: int = 12, width: int = 32,
                 hidden: int = 256, meta_dim: int = 12, size: int = 161):
        super().__init__()
        self.encoder = CNNEncoder(1, width)
        self.known = nn.Sequential(nn.Linear(known_dim, 64), nn.SiLU(inplace=True),
                                   nn.Linear(64, 64), nn.SiLU(inplace=True))
        feat = self.encoder.out_dim + 64
        self.trunk = nn.Sequential(nn.Linear(feat, hidden), nn.SiLU(inplace=True),
                                   nn.Linear(hidden, hidden), nn.SiLU(inplace=True))
        self.head = nn.Linear(hidden, 8 + 2 * coeff_dim)  # 4 scalars + mean/logvar
        self.coeff_dim = coeff_dim
        self.psf = PhysicalPSFRenderer(n_modes=20, size=size)

    def forward(self, x, known):
        h = self.trunk(torch.cat([self.encoder(x), self.known(known)], dim=1))
        o = self.head(h)
        mu = torch.cat([o[:, :4], o[:, 4:4 + self.coeff_dim]], dim=1)
        logvar = torch.cat([o[:, 4 + self.coeff_dim:8 + self.coeff_dim],
                            o[:, 8 + self.coeff_dim:]], dim=1)
        return mu, logvar.clamp(-6.0, 4.0)

    @staticmethod
    def nll(mu, logvar, target):
        return (0.5 * (logvar + (target - mu) ** 2 / logvar.exp().clamp_min(1e-8))).mean()
