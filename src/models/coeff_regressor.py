"""Direct supervised Zernike coefficient regressor from image + known metadata."""
from __future__ import annotations
import torch
import torch.nn as nn
from .psf_vae import CNNEncoder
from .psf_forward import PhysicalPSFRenderer

__all__ = ["CoeffRegressor"]


class CoeffRegressor(nn.Module):
    def __init__(self, known_dim=8, coeff_dim=12, width=32, hidden=256, size=161):
        super().__init__()
        self.encoder = CNNEncoder(1, width)
        self.meta = nn.Sequential(nn.Linear(known_dim, 64), nn.SiLU(inplace=True),
                                   nn.Linear(64, 64), nn.SiLU(inplace=True))
        self.head = nn.Sequential(nn.Linear(self.encoder.out_dim + 64, hidden),
                                  nn.SiLU(inplace=True), nn.Linear(hidden, coeff_dim))
        self.psf = PhysicalPSFRenderer(n_modes=20, size=size)
        self.coeff_dim = coeff_dim

    def forward(self, x, known):
        return self.head(torch.cat([self.encoder(x), self.meta(known)], dim=1))
