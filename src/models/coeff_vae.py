"""Zernike-coefficient VAE: a few FF layers predict coefficients -> GPU PSF."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .psf_vae import CNNEncoder
from .psf_forward import PhysicalPSFRenderer

__all__ = ["CoeffVAE"]


def _zernike_basis(n_modes: int, size: int) -> torch.Tensor:
    from psf.zernike import osa_to_nm, zernike
    x = np.linspace(-1.0, 1.0, size)
    xx, yy = np.meshgrid(x, x, indexing="xy")
    rho = np.hypot(xx, yy)
    phi = np.arctan2(yy, xx)
    maps = []
    for j in range(n_modes):
        n, m = osa_to_nm(j)
        maps.append(zernike(n, m, rho, phi))
    return torch.tensor(np.stack(maps), dtype=torch.float32)


class ZernikePSF(nn.Module):
    """Render a PSF from OSA Zernike coefficients (monochromatic, unit disk)."""

    def __init__(self, n_modes: int = 20, size: int = 161):
        super().__init__()
        self.size = size
        self.n_modes = n_modes
        basis = _zernike_basis(n_modes, size)
        self.register_buffer("basis", basis)
        mask = (basis.norm(dim=0) > 0).float().clone()
        self.register_buffer("mask", mask)
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, size), torch.linspace(-1.0, 1.0, size),
            indexing="ij")
        self.register_buffer("radius", torch.sqrt(xx ** 2 + yy ** 2))

    def forward(self, coeffs: torch.Tensor,
                meta: torch.Tensor | None = None) -> torch.Tensor:
        phase = torch.einsum("bm,mhw->bhw", coeffs, self.basis)
        b = phase.shape[0]
        if meta is not None:
            na = meta[:, 0] * 1.5
            lam = meta[:, 1] * 700.0
            pixel = meta[:, 2] * 150.0
            r_pix = na * self.size * pixel / lam.clamp_min(1e-6)
            r_norm = (2.0 * r_pix / self.size).clamp(min=1e-3, max=1.0)
            pupil_mask = (self.radius[None, ...] <= r_norm[:, None, None])
        else:
            pupil_mask = self.mask.bool()[None, ...].expand(b, -1, -1)
        phase = phase * pupil_mask.float()
        pupil = torch.exp(1j * phase)
        amp = torch.fft.fftshift(torch.fft.fft2(pupil), dim=(-2, -1)).abs() ** 2
        amp = amp.unsqueeze(1)
        return amp / amp.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)


class CoeffVAE(nn.Module):
    def __init__(self, latent_dim: int = 64, meta_dim: int = 12,
                 n_modes: int = 20, size: int = 161, width: int = 32):
        super().__init__()
        self.encoder = CNNEncoder(1, width)
        self.meta = nn.Sequential(
            nn.Linear(meta_dim, 64), nn.SiLU(inplace=True),
            nn.Linear(64, 64), nn.SiLU(inplace=True))
        feat = self.encoder.out_dim + 64
        self.mlp = nn.Sequential(
            nn.Linear(feat, 256), nn.SiLU(inplace=True),
            nn.Linear(256, 128), nn.SiLU(inplace=True))
        self.mu = nn.Linear(128, latent_dim)
        self.logvar = nn.Linear(128, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + 64, 256), nn.SiLU(inplace=True),
            nn.Linear(256, 256), nn.SiLU(inplace=True),
            nn.Linear(256, n_modes))
        self.psf = PhysicalPSFRenderer(n_modes=n_modes, size=size)
        self.n_modes = n_modes
        self.coeff_scale = 0.5
        mask = torch.ones(n_modes)
        mask[:3] = 0.0  # piston/tilt do not affect the intensity PSF
        self.register_buffer("mode_mask", mask)

    def encode(self, x, meta):
        h = self.mlp(torch.cat([self.encoder(x), self.meta(meta)], dim=1))
        return self.mu(h), self.logvar(h)

    def coeffs(self, z, meta):
        raw = self.decoder(torch.cat([z, self.meta(meta)], dim=1))
        return torch.tanh(raw) * self.coeff_scale * self.mode_mask

    def decode(self, z, meta):
        return self.psf(self.coeffs(z, meta), meta)

    def forward(self, x, meta):
        mu, logvar = self.encode(x, meta)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        coeffs = self.coeffs(z, meta)
        return self.psf(coeffs, meta), mu, logvar, z, coeffs
